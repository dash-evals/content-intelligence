"""Tests for the auto-tagging pipeline."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from content_intelligence.inference.runtime import InferenceRuntime
from content_intelligence.tagging.auto_tagger import AutoTagger, TaggerConfig


@pytest.fixture
def tagger(inference_runtime: InferenceRuntime) -> AutoTagger:
    config = TaggerConfig(confidence_threshold=0.5, max_tags_per_document=3)
    return AutoTagger(runtime=inference_runtime, config=config)


def test_tag_document_returns_tags(tagger: AutoTagger) -> None:
    result = tagger.tag_document(
        document_id="doc-1",
        text="This is a detailed engineering specification for the new API gateway.",
    )
    assert result.document_id == "doc-1"
    assert isinstance(result.tags, list)
    assert isinstance(result.scores, dict)
    assert len(result.tags) <= 3


def test_tag_document_short_text(tagger: AutoTagger) -> None:
    result = tagger.tag_document(
        document_id="doc-2",
        text="Too short",
    )
    assert result.tags == []
    assert result.needs_review is True


def test_tag_document_scanned_pdf(tagger: AutoTagger) -> None:
    result = tagger.tag_document(
        document_id="doc-3",
        text="Scanned  text  with   extra    spaces and\n\n\nartifacts",
        content_type="application/pdf",
    )
    assert result.ocr_applied is True


def test_tag_batch(tagger: AutoTagger) -> None:
    documents = [
        {"id": "doc-1", "text": "Engineering document about microservices architecture and deployment strategies."},
        {"id": "doc-2", "text": "Legal contract for the enterprise software licensing agreement with important terms."},
    ]
    results = tagger.tag_batch(documents)
    assert len(results) == 2
    assert results[0].document_id == "doc-1"
    assert results[1].document_id == "doc-2"


def test_tag_confidence_threshold() -> None:
    mock_session = MagicMock()
    logits = np.zeros((1, 48), dtype=np.float32)
    logits[0, 0] = 0.1  # very low confidence
    mock_session.run.return_value = [logits]

    mock_tokenizer = MagicMock()
    mock_tokenizer.return_value = {
        "input_ids": np.ones((1, 512), dtype=np.int64),
        "attention_mask": np.ones((1, 512), dtype=np.int64),
    }

    mock_redis = MagicMock()
    mock_redis.get.return_value = None
    mock_redis.setex.return_value = True
    mock_redis.zrevrange.return_value = []
    mock_redis.zincrby.return_value = 1.0

    from content_intelligence.inference.runtime import EmbeddingCache
    cache = EmbeddingCache(redis_client=mock_redis)
    runtime = InferenceRuntime(session=mock_session, tokenizer=mock_tokenizer, cache=cache)

    config = TaggerConfig(confidence_threshold=0.90)
    tagger = AutoTagger(runtime=runtime, config=config)

    result = tagger.tag_document(
        document_id="doc-low",
        text="A document with ambiguous content that doesn't clearly belong to any category in the taxonomy.",
    )
    assert result.needs_review is True
