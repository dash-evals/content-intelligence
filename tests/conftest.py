"""Shared test fixtures for the content intelligence test suite."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from content_intelligence.config import AppConfig, ModelConfig, RedisConfig
from content_intelligence.inference.runtime import EmbeddingCache, InferenceRuntime


@pytest.fixture
def app_config() -> AppConfig:
    return AppConfig(
        redis=RedisConfig(url="redis://localhost:6379/0"),
        model=ModelConfig(embedding_dim=384, max_sequence_length=512),
    )


@pytest.fixture
def mock_redis() -> MagicMock:
    redis = MagicMock()
    redis.get.return_value = None
    redis.setex.return_value = True
    redis.zrevrange.return_value = []
    redis.zincrby.return_value = 1.0
    return redis


@pytest.fixture
def embedding_cache(mock_redis: MagicMock) -> EmbeddingCache:
    return EmbeddingCache(redis_client=mock_redis, ttl=3600)


@pytest.fixture
def mock_session() -> MagicMock:
    session = MagicMock()
    session.run.return_value = [np.random.randn(1, 512, 384).astype(np.float32)]
    return session


@pytest.fixture
def mock_tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.return_value = {
        "input_ids": np.ones((1, 512), dtype=np.int64),
        "attention_mask": np.ones((1, 512), dtype=np.int64),
    }
    return tokenizer


@pytest.fixture
def inference_runtime(
    mock_session: MagicMock,
    mock_tokenizer: MagicMock,
    embedding_cache: EmbeddingCache,
) -> InferenceRuntime:
    return InferenceRuntime(
        session=mock_session,
        tokenizer=mock_tokenizer,
        cache=embedding_cache,
        max_length=512,
    )
