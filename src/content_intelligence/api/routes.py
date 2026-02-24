"""FastAPI endpoints for the content intelligence service.

This module defines the HTTP API for auto-tagging, summarization, and
content recommendations. In production, the API runs behind the Dash API
gateway which handles authentication, rate limiting, and request routing.

Endpoints:
- POST /v1/tag — tag a document or batch of documents
- POST /v1/summarize — generate summary for a document
- POST /v1/recommend — get content recommendations
- GET  /v1/health — health check for k8s readiness probes
- GET  /v1/metrics — Prometheus-compatible metrics endpoint

The API is designed to be called by the Kafka consumer pipeline (for async
processing during connector sync) and by the Dash agent (for real-time
content understanding during search).
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = structlog.get_logger()

app = FastAPI(
    title="Content Intelligence API",
    description="AI-powered content understanding for Dropbox Dash",
    version="0.4.0",
)


class TagRequest(BaseModel):
    document_id: str
    text: str
    content_type: str = "text/plain"


class TagBatchRequest(BaseModel):
    documents: list[TagRequest]


class TagResponse(BaseModel):
    document_id: str
    tags: list[str]
    scores: dict[str, float]
    confidence: float
    needs_review: bool


class SummarizeRequest(BaseModel):
    document_id: str
    text: str
    max_length: int = Field(default=200, ge=50, le=1000)


class SummarizeResponse(BaseModel):
    document_id: str
    extractive: str
    abstractive: str | None
    method: str
    sentence_count: int


class RecommendRequest(BaseModel):
    document_id: str
    org_id: str
    top_k: int = Field(default=10, ge=1, le=50)
    source_filter: list[str] = Field(default_factory=list)


class RecommendResponse(BaseModel):
    document_id: str
    recommendations: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    version: str
    models_loaded: bool


_tagger = None
_summarizer = None
_recommender = None


def init_services(tagger: Any, summarizer: Any, recommender: Any) -> None:
    """Initialize service dependencies. Called at startup."""
    global _tagger, _summarizer, _recommender
    _tagger = tagger
    _summarizer = summarizer
    _recommender = recommender


@app.post("/v1/tag", response_model=TagResponse)
async def tag_document(request: TagRequest) -> TagResponse:
    """Tag a single document with topic categories."""
    if _tagger is None:
        raise HTTPException(status_code=503, detail="Tagger not initialized")

    result = _tagger.tag_document(
        document_id=request.document_id,
        text=request.text,
        content_type=request.content_type,
    )
    return TagResponse(
        document_id=result.document_id,
        tags=result.tags,
        scores=result.scores,
        confidence=result.confidence,
        needs_review=result.needs_review,
    )


@app.post("/v1/tag/batch", response_model=list[TagResponse])
async def tag_batch(request: TagBatchRequest) -> list[TagResponse]:
    """Tag a batch of documents."""
    if _tagger is None:
        raise HTTPException(status_code=503, detail="Tagger not initialized")

    documents = [
        {"id": doc.document_id, "text": doc.text, "content_type": doc.content_type}
        for doc in request.documents
    ]
    results = _tagger.tag_batch(documents)
    return [
        TagResponse(
            document_id=r.document_id,
            tags=r.tags,
            scores=r.scores,
            confidence=r.confidence,
            needs_review=r.needs_review,
        )
        for r in results
    ]


@app.post("/v1/summarize", response_model=SummarizeResponse)
async def summarize_document(request: SummarizeRequest) -> SummarizeResponse:
    """Generate a summary for a document."""
    if _summarizer is None:
        raise HTTPException(status_code=503, detail="Summarizer not initialized")

    result = _summarizer.summarize(
        document_id=request.document_id,
        text=request.text,
    )
    return SummarizeResponse(
        document_id=result.document_id,
        extractive=result.extractive,
        abstractive=result.abstractive,
        method=result.method,
        sentence_count=result.sentence_count,
    )


@app.post("/v1/recommend", response_model=RecommendResponse)
async def get_recommendations(request: RecommendRequest) -> RecommendResponse:
    """Get content recommendations for a document."""
    if _recommender is None:
        raise HTTPException(status_code=503, detail="Recommender not initialized")

    from content_intelligence.recommendations.engine import RecommendationRequest

    rec_request = RecommendationRequest(
        document_id=request.document_id,
        org_id=request.org_id,
        top_k=request.top_k,
        source_filter=request.source_filter,
    )
    results = _recommender.recommend(rec_request)
    return RecommendResponse(
        document_id=request.document_id,
        recommendations=[
            {
                "document_id": r.document_id,
                "title": r.title,
                "source": r.source,
                "similarity_score": r.similarity_score,
                "content_preview": r.content_preview,
            }
            for r in results
        ],
    )


@app.get("/v1/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint for Kubernetes readiness probes."""
    return HealthResponse(
        status="healthy",
        version="0.4.0",
        models_loaded=_tagger is not None,
    )
