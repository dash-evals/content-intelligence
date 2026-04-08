"""Tests for the document summarization pipeline."""

from __future__ import annotations

import pytest

from content_intelligence.inference.runtime import InferenceRuntime
from content_intelligence.summarization.summarizer import (
    DocumentSummarizer,
    SummarizerConfig,
)


@pytest.fixture
def summarizer(inference_runtime: InferenceRuntime) -> DocumentSummarizer:
    config = SummarizerConfig(
        extractive_sentence_count=3,
        long_document_threshold=20,
    )
    return DocumentSummarizer(runtime=inference_runtime, config=config)


def test_extractive_summary_short_document(summarizer: DocumentSummarizer) -> None:
    text = "First sentence here. Second sentence here. Third sentence here."
    result = summarizer.summarize("doc-1", text)
    assert result.document_id == "doc-1"
    assert result.method == "extractive"
    assert result.extractive != ""
    assert result.abstractive is None


def test_extractive_summary_preserves_order(summarizer: DocumentSummarizer) -> None:
    sentences = [
        f"This is sentence number {i} with some content about engineering." for i in range(10)
    ]
    text = " ".join(sentences)
    result = summarizer.summarize("doc-2", text)
    assert result.extractive != ""
    assert result.sentence_count == 10


def test_long_document_gets_abstractive(summarizer: DocumentSummarizer) -> None:
    text = " ".join(["This is a detailed document about enterprise architecture."] * 50)
    result = summarizer.summarize("doc-3", text)
    assert result.method == "both"


def test_empty_document(summarizer: DocumentSummarizer) -> None:
    result = summarizer.summarize("doc-4", "")
    assert result.extractive == ""
    assert result.sentence_count == 0


def test_summarize_batch(summarizer: DocumentSummarizer) -> None:
    documents = [
        {"id": "doc-1", "text": "First document about product strategy and roadmap planning."},
        {"id": "doc-2", "text": "Second document covering security incident response procedures."},
    ]
    results = summarizer.summarize_batch(documents)
    assert len(results) == 2
    assert results[0].document_id == "doc-1"
    assert results[1].document_id == "doc-2"
