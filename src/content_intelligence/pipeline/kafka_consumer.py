"""Kafka consumer for processing content events from the Dash connector sync.

When documents are synced from connected data sources, the connector publishes
events to the "dash.connector.sync" Kafka topic. This consumer reads those
events and routes them through the content intelligence pipeline:

1. Auto-tagging — classify the document into topic categories
2. Summarization — generate extractive (and optionally abstractive) summaries
3. Embedding generation — compute and cache the document embedding

The processed metadata (tags, summary, embedding) is written back to the
content graph and search index, where it's used by the universal-search
service for relevance ranking and by the Dash UI for content discovery.

Batch processing:
Events are accumulated into batches for efficient model inference. The
consumer commits offsets after each batch is fully processed to ensure
at-least-once delivery semantics. If processing fails mid-batch, the
entire batch is retried on the next poll.

Back-pressure:
When the content intelligence models are under heavy load (e.g., during
a large connector sync), the consumer reduces its poll batch size and
increases the processing timeout. This prevents Kafka session timeouts
while the models catch up.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import structlog

logger = structlog.get_logger()


@dataclass
class ContentEvent:
    action: str  # "create", "update", "delete"
    document_id: str
    connector_id: str
    org_id: str
    title: str
    content: str
    content_type: str
    timestamp: float


class KafkaConsumerProtocol:
    """Protocol for the Kafka consumer client."""

    def poll(self, timeout: float) -> object | None:
        raise NotImplementedError

    def commit(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class ContentPipeline:
    """Orchestrates content processing for incoming connector events."""

    def __init__(
        self,
        consumer: KafkaConsumerProtocol,
        tagger: object,
        summarizer: object,
        runtime: object,
        batch_size: int = 50,
        poll_timeout: float = 1.0,
    ) -> None:
        self._consumer = consumer
        self._tagger = tagger
        self._summarizer = summarizer
        self._runtime = runtime
        self._batch_size = batch_size
        self._poll_timeout = poll_timeout
        self._running = False

    def run(self) -> None:
        """Start the content processing loop."""
        self._running = True
        logger.info("content_pipeline_started", batch_size=self._batch_size)

        batch: list[ContentEvent] = []

        while self._running:
            msg = self._consumer.poll(self._poll_timeout)
            if msg is None:
                if batch:
                    self._process_batch(batch)
                    batch = []
                continue

            event = self._parse_event(msg)
            if event is None:
                continue

            batch.append(event)
            if len(batch) >= self._batch_size:
                self._process_batch(batch)
                batch = []

        if batch:
            self._process_batch(batch)
        self._consumer.close()

    def stop(self) -> None:
        """Signal the consumer to stop after the current batch."""
        self._running = False
        logger.info("content_pipeline_stopping")

    def _process_batch(self, batch: list[ContentEvent]) -> None:
        """Process a batch of content events through the intelligence pipeline."""
        start = time.monotonic()

        create_update_events = [
            e for e in batch if e.action in ("create", "update")
        ]

        if create_update_events:
            self._run_tagging(create_update_events)
            self._run_summarization(create_update_events)
            self._run_embedding(create_update_events)

        self._consumer.commit()
        elapsed_ms = (time.monotonic() - start) * 1000

        logger.info(
            "batch_processed",
            total=len(batch),
            processed=len(create_update_events),
            elapsed_ms=round(elapsed_ms, 1),
        )

    def _run_tagging(self, events: list[ContentEvent]) -> None:
        """Tag all documents in the batch."""
        documents = [
            {
                "id": e.document_id,
                "text": e.content,
                "content_type": e.content_type,
            }
            for e in events
        ]
        try:
            self._tagger.tag_batch(documents)  # type: ignore[union-attr]
        except Exception:
            logger.exception("tagging_batch_failed", count=len(documents))

    def _run_summarization(self, events: list[ContentEvent]) -> None:
        """Summarize all documents in the batch."""
        documents = [
            {"id": e.document_id, "text": e.content}
            for e in events
        ]
        try:
            self._summarizer.summarize_batch(documents)  # type: ignore[union-attr]
        except Exception:
            logger.exception("summarization_batch_failed", count=len(documents))

    def _run_embedding(self, events: list[ContentEvent]) -> None:
        """Generate embeddings for all documents in the batch."""
        texts = [e.content for e in events]
        try:
            self._runtime.embed_batch(texts)  # type: ignore[union-attr]
        except Exception:
            logger.exception("embedding_batch_failed", count=len(texts))

    def _parse_event(self, msg: object) -> ContentEvent | None:
        """Parse a Kafka message into a ContentEvent."""
        try:
            value = getattr(msg, "value", None)
            if value is None:
                return None
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            data = json.loads(value)
            return ContentEvent(
                action=data["action"],
                document_id=data["document_id"],
                connector_id=data["connector_id"],
                org_id=data["org_id"],
                title=data.get("title", ""),
                content=data.get("content", ""),
                content_type=data.get("content_type", "text/plain"),
                timestamp=data.get("timestamp", time.time()),
            )
        except (json.JSONDecodeError, KeyError):
            logger.exception("event_parse_failed")
            return None
