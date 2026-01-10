"""Centralized configuration for the content-intelligence service.

All settings are loaded from environment variables with sensible defaults
for local development. In production, secrets are fetched from Dropbox's
app_secrets service at startup.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RedisConfig:
    url: str = "redis://localhost:6379/0"
    embedding_cache_ttl: int = 3600  # 1 hour
    tag_cache_ttl: int = 1800  # 30 minutes
    max_connections: int = 50
    socket_timeout: float = 2.0


@dataclass(frozen=True)
class ModelConfig:
    s3_bucket: str = "dash-models-prod"
    tagger_model: str = "dash-content-tagger-v3"
    summarizer_model: str = "dash-summarizer-v2"
    embedding_model: str = "all-MiniLM-L6-v2"
    onnx_execution_provider: str = "CPUExecutionProvider"
    max_sequence_length: int = 512
    embedding_dim: int = 384


@dataclass(frozen=True)
class KafkaConfig:
    brokers: str = "localhost:9092"
    consumer_group: str = "content-intelligence"
    topic: str = "dash.connector.sync"
    max_poll_interval_ms: int = 300000
    session_timeout_ms: int = 10000


@dataclass(frozen=True)
class MLflowConfig:
    tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "content-intelligence"
    registry_uri: str = "http://localhost:5000"


@dataclass(frozen=True)
class AppConfig:
    redis: RedisConfig = field(default_factory=RedisConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    kafka: KafkaConfig = field(default_factory=KafkaConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)
    debug: bool = False
    log_level: str = "INFO"


def load_config() -> AppConfig:
    """Load configuration from environment variables."""
    return AppConfig(
        redis=RedisConfig(
            url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            embedding_cache_ttl=int(os.getenv("EMBEDDING_CACHE_TTL", "3600")),
        ),
        model=ModelConfig(
            s3_bucket=os.getenv("MODEL_BUCKET", "dash-models-prod"),
            onnx_execution_provider=os.getenv(
                "ONNX_EXECUTION_PROVIDER", "CPUExecutionProvider"
            ),
        ),
        kafka=KafkaConfig(
            brokers=os.getenv("KAFKA_BROKERS", "localhost:9092"),
        ),
        mlflow=MLflowConfig(
            tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
        ),
        debug=os.getenv("DEBUG", "").lower() == "true",
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )
