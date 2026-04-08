"""ONNX Runtime inference wrapper with Redis embedding cache.

This module provides the core inference infrastructure for the content
intelligence service. All transformer models are exported to ONNX format
and served through ONNX Runtime for ~3x lower latency compared to native
PyTorch inference.

Embedding cache strategy:
Document embeddings are cached in Redis using a cache-aside pattern. The
cache key is a SHA-256 hash of the document content (truncated to the model's
max sequence length). This means identical content always produces the same
cache key, regardless of document ID or metadata changes.

Cache warming (CINT-6):
When Redis evicts cached embeddings (due to memory pressure or TTL expiry),
the next inference request for that document hits the ONNX Runtime cold path,
which takes ~150ms per document vs ~2ms for a cache hit. Under heavy eviction,
this causes p99 latency spikes.

The initial fix (this file) adds a background cache warmer that pre-computes
embeddings for frequently accessed documents based on access frequency tracking.
This reduced p99 spikes from 2s to 800ms, but we still need predictive warming
based on time-of-day access patterns to hit the 500ms SLA target.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import structlog

logger = structlog.get_logger()


class ModelSession(Protocol):
    """Protocol for ONNX Runtime inference sessions."""

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]: ...


class TokenizerProtocol(Protocol):
    """Protocol for HuggingFace tokenizers."""

    def __call__(
        self,
        text: str | list[str],
        max_length: int,
        padding: str,
        truncation: bool,
        return_tensors: str,
    ) -> dict[str, np.ndarray]: ...


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions_detected: int = 0
    warm_ops: int = 0


class EmbeddingCache:
    """Redis-backed embedding cache with access frequency tracking."""

    def __init__(self, redis_client: object, ttl: int = 3600) -> None:
        self._redis = redis_client
        self._ttl = ttl
        self._stats = CacheStats()
        self._prefix = "cint:emb:"
        self._freq_prefix = "cint:freq:"

    def get(self, content_hash: str) -> np.ndarray | None:
        key = f"{self._prefix}{content_hash}"
        data = self._redis.get(key)  # type: ignore[union-attr]
        if data is not None:
            self._stats.hits += 1
            self._track_access(content_hash)
            return np.frombuffer(data, dtype=np.float32)
        self._stats.misses += 1
        return None

    def put(self, content_hash: str, embedding: np.ndarray) -> None:
        key = f"{self._prefix}{content_hash}"
        self._redis.setex(key, self._ttl, embedding.tobytes())  # type: ignore[union-attr]
        self._track_access(content_hash)

    def get_frequent_keys(self, top_k: int = 100) -> list[str]:
        """Return the most frequently accessed content hashes for cache warming."""
        freq_keys = self._redis.zrevrange(  # type: ignore[union-attr]
            f"{self._freq_prefix}access_counts", 0, top_k - 1
        )
        return [k.decode() if isinstance(k, bytes) else k for k in (freq_keys or [])]

    def _track_access(self, content_hash: str) -> None:
        self._redis.zincrby(  # type: ignore[union-attr]
            f"{self._freq_prefix}access_counts", 1, content_hash
        )

    @property
    def stats(self) -> CacheStats:
        return self._stats


class InferenceRuntime:
    """ONNX Runtime wrapper for transformer model inference.

    Provides embedding generation, text classification, and sequence-to-sequence
    inference backed by ONNX-optimized models with Redis caching.
    """

    def __init__(
        self,
        session: ModelSession,
        tokenizer: TokenizerProtocol,
        cache: EmbeddingCache,
        max_length: int = 512,
    ) -> None:
        self._session = session
        self._tokenizer = tokenizer
        self._cache = cache
        self._max_length = max_length

    def embed(self, text: str) -> np.ndarray:
        """Generate an embedding for a text string, using cache when available."""
        content_hash = self._hash_content(text)
        cached = self._cache.get(content_hash)
        if cached is not None:
            return cached

        start = time.monotonic()
        inputs = self._tokenizer(
            text,
            max_length=self._max_length,
            padding="max_length",
            truncation=True,
            return_tensors="np",
        )
        outputs = self._session.run(None, dict(inputs))
        embedding = outputs[0].mean(axis=1).squeeze().astype(np.float32)
        elapsed_ms = (time.monotonic() - start) * 1000

        self._cache.put(content_hash, embedding)
        logger.info("embedding_generated", elapsed_ms=round(elapsed_ms, 1))
        return embedding

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        """Generate embeddings for a batch, using cache for known texts."""
        results: list[np.ndarray] = []
        uncached_texts: list[str] = []
        uncached_indices: list[int] = []

        for i, text in enumerate(texts):
            content_hash = self._hash_content(text)
            cached = self._cache.get(content_hash)
            if cached is not None:
                results.append(cached)
            else:
                results.append(np.array([]))  # placeholder
                uncached_texts.append(text)
                uncached_indices.append(i)

        if uncached_texts:
            inputs = self._tokenizer(
                uncached_texts,
                max_length=self._max_length,
                padding="max_length",
                truncation=True,
                return_tensors="np",
            )
            outputs = self._session.run(None, dict(inputs))
            embeddings = outputs[0].mean(axis=1).astype(np.float32)

            for j, idx in enumerate(uncached_indices):
                emb = embeddings[j]
                results[idx] = emb
                self._cache.put(self._hash_content(uncached_texts[j]), emb)

        return results

    def classify(self, text: str) -> list[tuple[str, float]]:
        """Run text classification and return label-score pairs."""
        inputs = self._tokenizer(
            text,
            max_length=self._max_length,
            padding="max_length",
            truncation=True,
            return_tensors="np",
        )
        outputs = self._session.run(None, dict(inputs))
        logits = outputs[0].squeeze()
        probs = _softmax(logits)
        return [(f"label_{i}", float(p)) for i, p in enumerate(probs)]

    def warm_cache(self, texts: list[str]) -> int:
        """Pre-compute and cache embeddings for a list of documents.

        Used by the background cache warmer to reduce cold-path inference
        during peak traffic. Returns the number of embeddings computed.
        """
        warmed = 0
        for text in texts:
            content_hash = self._hash_content(text)
            if self._cache.get(content_hash) is None:
                self.embed(text)
                warmed += 1
                self._cache._stats.warm_ops += 1
        logger.info("cache_warm_complete", warmed=warmed, total=len(texts))
        return warmed

    def _hash_content(self, text: str) -> str:
        truncated = text[: self._max_length * 4]  # rough char estimate
        return hashlib.sha256(truncated.encode()).hexdigest()[:32]


def _softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - np.max(logits))
    return exp / exp.sum()
