# Content Intelligence Architecture

## System overview

The content-intelligence service provides the AI-powered content understanding
layer for Dropbox Dash. It processes documents from connected data sources to
extract structured metadata — tags, summaries, and embeddings — that power
search relevance, content discovery, and smart recommendations.

## Processing pipeline

### Event flow

```
Connector → Kafka ("dash.connector.sync") → Content Pipeline
    ├── Auto-Tagger (ONNX) → tags → Content Graph + Search Index
    ├── Summarizer (ONNX) → summaries → Content Graph + Search Index
    └── Embedding Generator → vectors → Redis Cache + Vector Store
```

When a document is synced from a connected data source, the connector
publishes an event to Kafka. The content pipeline consumer processes the
event through three stages: tagging, summarization, and embedding generation.
The results are written to the content graph (for the Dash UI) and the
search index (for the universal-search service).

### Auto-tagging (`src/content_intelligence/tagging/auto_tagger.py`)

Documents are classified into 48 topic categories using a fine-tuned
DistilBERT model exported to ONNX. The label space covers enterprise
content domains: engineering, legal, finance, HR, product, marketing, etc.

- Model: DistilBERT fine-tuned on 200K Dash documents
- Inference: ONNX Runtime (~15ms per document on CPU)
- Confidence threshold: 0.65 (below threshold → flagged for manual review)
- OCR preprocessing: Tesseract OCR for scanned PDFs and images (CINT-1)

Current accuracy: F1=0.79 overall, dropping to ~0.78 for scanned PDFs after
the OCR preprocessing fix. Target: F1 >= 0.80.

### Summarization (`src/content_intelligence/summarization/summarizer.py`)

Two summary types:

| Type | Method | Speed | Quality | Use case |
|---|---|---|---|---|
| Extractive | TF-IDF + position scoring | ~5ms | ROUGE-L 0.42 | Search snippets, fallback |
| Abstractive | Fine-tuned BART (ONNX) | ~50ms | ROUGE-L 0.38 | Dash UI display (CINT-2) |

Short documents (< 1000 tokens) get extractive-only. Long documents get both.
Abstractive summaries are validated against the source using an embedding
cosine similarity check to detect hallucinations.

### Content recommendations (`src/content_intelligence/recommendations/engine.py`)

Related document suggestions based on embedding similarity:

1. Document embedding computed at ingestion (sentence-transformers, 384-dim)
2. Embeddings cached in Redis with access frequency tracking
3. Cosine similarity against org-scoped candidate set
4. Results filtered by data source and freshness

Known issue: stale recommendations when document content is updated but
embedding is not recomputed (CINT-3).

## Inference infrastructure

### ONNX Runtime (`src/content_intelligence/inference/runtime.py`)

All transformer models are exported to ONNX and served through ONNX Runtime
for ~3x lower latency vs native PyTorch. The runtime wraps model sessions
with tokenization, batching, and caching.

### Redis embedding cache

Embeddings are cached using a cache-aside pattern:
- Key: `SHA256(content[:max_seq_len * 4])` (content-addressed)
- TTL: 1 hour (configurable)
- Hit rate: ~85% on production traffic

Cache eviction causes latency spikes (CINT-6) because the ONNX cold path
is ~150ms vs ~2ms for a cache hit. The background cache warmer pre-computes
embeddings for frequently accessed documents to reduce cold-path hits.

## Evaluation (`src/content_intelligence/evaluation/framework.py`)

Model quality is tracked using:
- **Tagging**: precision, recall, F1 against 500 human-annotated documents
- **Summarization**: ROUGE-L, BERTScore F1 against human-written summaries
- **MLflow**: experiment tracking, model versioning, A/B comparison

## Infrastructure

- **Language**: Python 3.12
- **ML frameworks**: Hugging Face Transformers, sentence-transformers, ONNX Runtime
- **Cache**: Redis (embeddings, tag results)
- **Storage**: S3 (model artifacts, evaluation sets)
- **Message queue**: Kafka (connector sync events)
- **Experiment tracking**: MLflow
- **API**: FastAPI
- **CI/CD**: GitHub Actions + Bazel
- **Metrics**: Vortex2 → Grafana
