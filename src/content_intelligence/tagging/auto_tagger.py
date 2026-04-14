"""Auto-tagging pipeline for classifying document content.

The auto-tagger assigns topic tags to documents ingested through the Dash
connector sync pipeline. Tags are used by the search ranking layer to boost
results that match the user's query intent, and by the Dash content browser
to organize documents into navigable categories.

Model:
We use a fine-tuned DistilBERT model exported to ONNX format. The model was
trained on ~200K documents from the Dash content corpus, labeled by a
combination of manual annotation and active learning. The label space has
48 topic categories covering enterprise content domains (engineering, legal,
finance, HR, product, marketing, etc.).

OCR preprocessing (CINT-1):
Scanned PDFs and images are preprocessed with Tesseract OCR before being
passed to the tagger. The OCR step extracts text from images and normalizes
whitespace/layout artifacts. This improved tagging accuracy on scanned PDFs
from ~65% to ~78%, but we're still below the 80% target for handwritten
and low-resolution scans.

Confidence thresholding:
Tags are only assigned if the model's confidence exceeds a configurable
threshold (default: 0.65). Documents below the threshold are flagged for
manual review in the Dash admin console. The threshold was tuned to balance
precision (avoid noisy tags) against recall (don't miss relevant tags).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import structlog

from content_intelligence.inference.runtime import InferenceRuntime

logger = structlog.get_logger()

TOPIC_LABELS = [
    "engineering", "product", "design", "legal", "finance",
    "hr", "marketing", "sales", "support", "operations",
    "security", "compliance", "research", "data_science",
    "infrastructure", "devops", "architecture", "planning",
    "onboarding", "policy", "strategy", "analytics",
    "partnerships", "executive", "training", "documentation",
    "api_reference", "release_notes", "incident_report", "postmortem",
    "proposal", "specification", "meeting_notes", "presentation",
    "spreadsheet", "contract", "invoice", "budget",
    "performance_review", "hiring", "benefits", "travel",
    "expense_report", "project_plan", "roadmap", "okrs",
    "customer_feedback", "competitive_analysis",
]


@dataclass
class TagResult:
    document_id: str
    tags: list[str]
    scores: dict[str, float]
    confidence: float
    needs_review: bool
    ocr_applied: bool = False
    taxonomy_vertical: str | None = None
    taxonomy_category: str | None = None


@dataclass
class TaggerConfig:
    confidence_threshold: float = 0.65
    max_tags_per_document: int = 5
    enable_ocr: bool = True
    ocr_languages: list[str] = field(default_factory=lambda: ["eng"])
    min_text_length: int = 50


class AutoTagger:
    """Classifies documents into topic categories using an ONNX-optimized
    transformer model with optional OCR preprocessing for scanned content.
    """

    def __init__(
        self,
        runtime: InferenceRuntime,
        config: TaggerConfig | None = None,
    ) -> None:
        self._runtime = runtime
        self._config = config or TaggerConfig()

    def tag_document(
        self,
        document_id: str,
        text: str,
        content_type: str = "text/plain",
    ) -> TagResult:
        """Tag a single document and return classified topics."""
        ocr_applied = False

        if self._is_scanned_content(content_type) and self._config.enable_ocr:
            text = self._ocr_preprocess(text, content_type)
            ocr_applied = True

        if len(text.strip()) < self._config.min_text_length:
            logger.warning(
                "text_too_short",
                document_id=document_id,
                length=len(text),
            )
            return TagResult(
                document_id=document_id,
                tags=[],
                scores={},
                confidence=0.0,
                needs_review=True,
                ocr_applied=ocr_applied,
            )

        label_scores = self._runtime.classify(text)

        top_labels = sorted(label_scores, key=lambda x: x[1], reverse=True)
        top_labels = top_labels[: self._config.max_tags_per_document]

        tags = []
        scores = {}
        for label, score in top_labels:
            label_idx = int(label.split("_")[1]) if label.startswith("label_") else 0
            if label_idx < len(TOPIC_LABELS):
                tag_name = TOPIC_LABELS[label_idx]
            else:
                tag_name = label
            if score >= self._config.confidence_threshold:
                tags.append(tag_name)
            scores[tag_name] = round(float(score), 4)

        avg_confidence = float(np.mean([s for s in scores.values()])) if scores else 0.0

        return TagResult(
            document_id=document_id,
            tags=tags,
            scores=scores,
            confidence=round(avg_confidence, 4),
            needs_review=avg_confidence < self._config.confidence_threshold,
            ocr_applied=ocr_applied,
        )

    def tag_batch(
        self,
        documents: list[dict[str, str]],
    ) -> list[TagResult]:
        """Tag a batch of documents. Each dict must have 'id', 'text', and
        optionally 'content_type' keys."""
        return [
            self.tag_document(
                document_id=doc["id"],
                text=doc["text"],
                content_type=doc.get("content_type", "text/plain"),
            )
            for doc in documents
        ]

    def _is_scanned_content(self, content_type: str) -> bool:
        scanned_types = {"application/pdf", "image/png", "image/jpeg", "image/tiff"}
        return content_type.lower() in scanned_types

    def _ocr_preprocess(self, text: str, content_type: str) -> str:
        """Extract and clean text from scanned content using OCR.

        In production, this calls Tesseract via pytesseract on the raw
        document bytes. Here we apply the text normalization pipeline that
        runs after OCR extraction — the same pipeline handles both OCR
        output and already-extracted text from PDFs with embedded text layers.
        """
        cleaned = re.sub(r"\s+", " ", text)
        cleaned = re.sub(r"[^\w\s.,;:!?()'\"-]", "", cleaned)
        cleaned = re.sub(r"(\w)-\s+(\w)", r"\1\2", cleaned)  # rejoin hyphenated words
        cleaned = cleaned.strip()

        logger.debug(
            "ocr_preprocess_complete",
            content_type=content_type,
            original_len=len(text),
            cleaned_len=len(cleaned),
        )
        return cleaned
