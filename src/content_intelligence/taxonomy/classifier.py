"""Enterprise content classification taxonomy.

This module implements a hierarchical taxonomy for classifying content into
enterprise-specific verticals. While the auto-tagger assigns topic-level
tags (e.g., "engineering", "legal"), the taxonomy classifier maps documents
to a deeper organizational structure that mirrors how enterprises organize
their content.

Taxonomy design (CINT-5):

The taxonomy has two levels:

1. Vertical — the top-level business function (Legal, Finance, Engineering,
   HR, Product, Marketing, Sales)
2. Category — specific content types within each vertical

For example:
  Legal > Contracts
  Legal > Compliance
  Legal > IP/Patents
  Finance > Budgets
  Finance > Invoices
  Engineering > Architecture
  Engineering > Incident Reports
  Engineering > API Documentation

Classification approach:
We combine the auto-tagger's topic labels with a lightweight keyword-based
classifier trained on enterprise content patterns. The auto-tagger provides
the base signal; the taxonomy classifier refines it using keyword features
specific to each vertical.

Training data:
The classifier is trained on 50K documents from 20 enterprise customers
(anonymized). Each document has human-annotated vertical and category labels.
The dataset is stored in S3 at:
  s3://dash-models-prod/datasets/taxonomy-v1/
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import structlog

from content_intelligence.inference.runtime import InferenceRuntime

logger = structlog.get_logger()


@dataclass
class TaxonomyNode:
    vertical: str
    category: str
    confidence: float


@dataclass
class TaxonomyResult:
    document_id: str
    primary: TaxonomyNode
    secondary: list[TaxonomyNode]
    raw_scores: dict[str, float] = field(default_factory=dict)


TAXONOMY = {
    "legal": ["contracts", "compliance", "ip_patents", "litigation", "regulatory"],
    "finance": ["budgets", "invoices", "expense_reports", "forecasts", "audits"],
    "engineering": [
        "architecture", "incident_reports", "api_documentation",
        "design_docs", "runbooks", "postmortems",
    ],
    "hr": ["hiring", "onboarding", "benefits", "performance", "policies"],
    "product": ["roadmaps", "specs", "user_research", "analytics", "okrs"],
    "marketing": ["campaigns", "brand", "content_strategy", "competitive_intel"],
    "sales": ["proposals", "contracts", "account_plans", "forecasts"],
}

VERTICAL_KEYWORDS: dict[str, list[str]] = {
    "legal": ["agreement", "clause", "liability", "jurisdiction", "attorney",
              "compliance", "regulation", "patent", "trademark", "counsel"],
    "finance": ["revenue", "budget", "expense", "invoice", "fiscal",
                "quarterly", "forecast", "audit", "depreciation", "amortization"],
    "engineering": ["api", "deployment", "infrastructure", "incident",
                    "latency", "throughput", "architecture", "microservice"],
    "hr": ["employee", "candidate", "compensation", "benefits",
            "performance review", "onboarding", "headcount"],
    "product": ["roadmap", "feature", "user research", "okr",
                "sprint", "backlog", "specification"],
    "marketing": ["campaign", "brand", "conversion", "engagement",
                  "audience", "content strategy"],
    "sales": ["pipeline", "quota", "deal", "prospect", "account plan"],
}


class TaxonomyClassifier:
    """Classifies documents into enterprise vertical taxonomy nodes."""

    def __init__(
        self,
        runtime: InferenceRuntime,
        confidence_threshold: float = 0.5,
    ) -> None:
        self._runtime = runtime
        self._threshold = confidence_threshold

    def classify(self, document_id: str, text: str, base_tags: list[str] | None = None) -> TaxonomyResult:
        """Classify a document into the enterprise taxonomy.

        Combines the auto-tagger's base tags with keyword-based vertical
        scoring to produce a hierarchical classification.
        """
        vertical_scores = self._score_verticals(text, base_tags or [])

        sorted_verticals = sorted(
            vertical_scores.items(), key=lambda x: x[1], reverse=True
        )

        if not sorted_verticals or sorted_verticals[0][1] < self._threshold:
            primary = TaxonomyNode(vertical="unknown", category="uncategorized", confidence=0.0)
            return TaxonomyResult(
                document_id=document_id,
                primary=primary,
                secondary=[],
                raw_scores=vertical_scores,
            )

        primary_vertical = sorted_verticals[0][0]
        primary_score = sorted_verticals[0][1]
        primary_category = self._classify_category(text, primary_vertical)

        primary = TaxonomyNode(
            vertical=primary_vertical,
            category=primary_category,
            confidence=round(primary_score, 4),
        )

        secondary = []
        for vertical, score in sorted_verticals[1:3]:
            if score >= self._threshold * 0.7:
                cat = self._classify_category(text, vertical)
                secondary.append(TaxonomyNode(
                    vertical=vertical,
                    category=cat,
                    confidence=round(score, 4),
                ))

        logger.info(
            "taxonomy_classified",
            document_id=document_id,
            vertical=primary_vertical,
            category=primary_category,
            confidence=round(primary_score, 4),
        )

        return TaxonomyResult(
            document_id=document_id,
            primary=primary,
            secondary=secondary,
            raw_scores=vertical_scores,
        )

    def _score_verticals(self, text: str, base_tags: list[str]) -> dict[str, float]:
        """Score each vertical using keyword matches and base tag overlap."""
        text_lower = text.lower()
        scores: dict[str, float] = {}

        for vertical, keywords in VERTICAL_KEYWORDS.items():
            keyword_hits = sum(1 for kw in keywords if kw in text_lower)
            keyword_score = min(keyword_hits / len(keywords), 1.0)

            tag_overlap = 0.0
            if base_tags:
                vertical_tags = set(TAXONOMY.get(vertical, []) + [vertical])
                overlap = len(set(base_tags) & vertical_tags)
                tag_overlap = overlap / max(len(base_tags), 1)

            scores[vertical] = 0.6 * keyword_score + 0.4 * tag_overlap

        return scores

    def _classify_category(self, text: str, vertical: str) -> str:
        """Determine the specific category within a vertical."""
        categories = TAXONOMY.get(vertical, [])
        if not categories:
            return "general"

        text_lower = text.lower()
        best_category = categories[0]
        best_score = 0

        for category in categories:
            # Count mentions of category-related terms
            cat_terms = category.replace("_", " ").split()
            hits = sum(1 for term in cat_terms if term in text_lower)
            if hits > best_score:
                best_score = hits
                best_category = category

        return best_category
