"""Content recommendation engine powered by embedding similarity.

The recommendation engine suggests related documents based on semantic
similarity of their content embeddings. When a user views a document in
Dash, the engine finds the nearest neighbors in the embedding space and
returns them as "Related content" suggestions.

Embedding strategy:
We use sentence-transformers (all-MiniLM-L6-v2) to generate 384-dim dense
embeddings for each document. Embeddings are computed at ingestion time by
the Kafka consumer pipeline and cached in Redis. At query time, we retrieve
the target document's embedding and find the K nearest neighbors using
cosine similarity.

Freshness problem (CINT-3):
The current implementation returns stale recommendations because embeddings
are only computed at initial ingestion. When a document is updated, its
embedding isn't refreshed, so the recommendations don't reflect the new
content. The fix (in progress) adds TTL-based freshness scoring that
down-weights recommendations from documents whose embeddings are older
than their last-modified timestamp.

Scope filtering:
Recommendations are scoped to the user's org to prevent cross-tenant
data leakage. Within an org, results can be filtered by data source
(e.g., show only Confluence recommendations when viewing a Confluence page).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import structlog

from content_intelligence.inference.runtime import InferenceRuntime

logger = structlog.get_logger()


@dataclass
class Recommendation:
    document_id: str
    title: str
    source: str
    similarity_score: float
    freshness_score: float
    final_score: float
    content_preview: str


@dataclass
class RecommendationRequest:
    document_id: str
    org_id: str
    top_k: int = 10
    source_filter: list[str] = field(default_factory=list)
    exclude_ids: list[str] = field(default_factory=list)


class DocumentStore(object):
    """Abstract interface for the document metadata store."""

    def get_embedding(self, document_id: str) -> np.ndarray | None:
        raise NotImplementedError

    def get_document(self, document_id: str) -> dict | None:
        raise NotImplementedError

    def get_org_document_ids(
        self, org_id: str, source_filter: list[str] | None = None
    ) -> list[str]:
        raise NotImplementedError


class RecommendationEngine:
    """Generates content recommendations using embedding similarity with
    TTL-based freshness scoring.

    The freshness score penalizes documents whose embeddings are older than
    their last-modified timestamp. This addresses CINT-3 where stale
    embeddings caused recommendations to not reflect updated content.

    Freshness decay formula:
      freshness = exp(-decay_rate * staleness_hours)

    Where staleness_hours is the time since the embedding was last computed
    relative to the document's last modification. A decay_rate of 0.01 means
    a document whose embedding is 72 hours stale gets a freshness score of
    ~0.49, effectively halving its recommendation weight.
    """

    FRESHNESS_DECAY_RATE = 0.01

    def __init__(
        self,
        runtime: InferenceRuntime,
        doc_store: DocumentStore,
    ) -> None:
        self._runtime = runtime
        self._doc_store = doc_store

    def recommend(self, request: RecommendationRequest) -> list[Recommendation]:
        """Find the most similar documents to the target document."""
        start = time.monotonic()

        target_embedding = self._doc_store.get_embedding(request.document_id)
        if target_embedding is None:
            logger.warning(
                "no_embedding_for_target",
                document_id=request.document_id,
            )
            return []

        candidate_ids = self._doc_store.get_org_document_ids(
            request.org_id, request.source_filter or None
        )

        exclude_set = set(request.exclude_ids) | {request.document_id}
        candidate_ids = [cid for cid in candidate_ids if cid not in exclude_set]

        scored = self._score_candidates_with_freshness(target_embedding, candidate_ids)
        scored.sort(key=lambda x: x[3], reverse=True)  # sort by final_score
        top_candidates = scored[: request.top_k]

        recommendations = []
        for doc_id, sim_score, fresh_score, final in top_candidates:
            doc = self._doc_store.get_document(doc_id)
            if doc is None:
                continue
            recommendations.append(
                Recommendation(
                    document_id=doc_id,
                    title=doc.get("title", ""),
                    source=doc.get("source", ""),
                    similarity_score=round(float(sim_score), 4),
                    freshness_score=round(float(fresh_score), 4),
                    final_score=round(float(final), 4),
                    content_preview=doc.get("content", "")[:200],
                )
            )

        elapsed_ms = (time.monotonic() - start) * 1000
        logger.info(
            "recommendations_generated",
            document_id=request.document_id,
            candidates=len(candidate_ids),
            results=len(recommendations),
            elapsed_ms=round(elapsed_ms, 1),
        )
        return recommendations

    def _score_candidates_with_freshness(
        self,
        target_embedding: np.ndarray,
        candidate_ids: list[str],
    ) -> list[tuple[str, float, float, float]]:
        """Compute cosine similarity with freshness decay for all candidates.

        Returns tuples of (doc_id, similarity, freshness, final_score).
        """
        scored = []
        target_norm = np.linalg.norm(target_embedding)
        if target_norm == 0:
            return scored

        for doc_id in candidate_ids:
            candidate_embedding = self._doc_store.get_embedding(doc_id)
            if candidate_embedding is None:
                continue

            candidate_norm = np.linalg.norm(candidate_embedding)
            if candidate_norm == 0:
                continue

            similarity = float(
                np.dot(target_embedding, candidate_embedding)
                / (target_norm * candidate_norm)
            )

            doc = self._doc_store.get_document(doc_id)
            freshness = self._compute_freshness(doc)
            final_score = similarity * freshness

            scored.append((doc_id, similarity, freshness, final_score))

        return scored

    def _compute_freshness(self, doc: dict | None) -> float:
        """Compute freshness decay based on embedding staleness.

        If the document's embedding was computed before its last update,
        apply an exponential decay penalty proportional to the staleness.
        """
        if doc is None:
            return 1.0

        embedding_ts = doc.get("embedding_updated_at", 0)
        content_ts = doc.get("updated_at", 0)

        if embedding_ts >= content_ts or content_ts == 0:
            return 1.0

        staleness_hours = (content_ts - embedding_ts) / 3600.0
        return float(np.exp(-self.FRESHNESS_DECAY_RATE * staleness_hours))

    def recompute_embedding(self, document_id: str, text: str) -> np.ndarray:
        """Recompute and store a document's embedding after content update.

        This is called by the ingestion pipeline when a document is updated
        to keep recommendations fresh. Without this, the recommendation
        engine uses stale embeddings computed at initial ingestion (CINT-3).
        """
        embedding = self._runtime.embed(text)
        logger.info(
            "embedding_recomputed",
            document_id=document_id,
            dim=len(embedding),
        )
        return embedding
