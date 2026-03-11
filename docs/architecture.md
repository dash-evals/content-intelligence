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

### Summarization (`src/content_intelligence/summarization/summarizer.py`)

Extractive summarization using TF-IDF scoring with positional bias.
Selects the most informative sentences from the source document.

- Current scores: ROUGE-L 0.42, BERTScore F1 0.86
- Short documents (< 1000 tokens) get extractive summaries

### Content recommendations (`src/content_intelligence/recommendations/engine.py`)

Related document suggestions based on embedding similarity:

1. Document embedding computed at ingestion (sentence-transformers, 384-dim)
2. Embeddings cached in Redis
3. Cosine similarity against org-scoped candidate set

## Inference infrastructure

### ONNX Runtime (`src/content_intelligence/inference/runtime.py`)

All transformer models are exported to ONNX and served through ONNX Runtime
for ~3x lower latency vs native PyTorch. The runtime wraps model sessions
with tokenization, batching, and caching.

### Redis embedding cache

Embeddings are cached using a cache-aside pattern:
- Key: `SHA256(content[:max_seq_len * 4])` (content-addressed)
- TTL: 1 hour (configurable)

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
