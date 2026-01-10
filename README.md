# content-intelligence

AI-powered content understanding for [Dropbox Dash](https://dash.dropbox.com) —
auto-tagging, smart summaries, and content recommendations across all connected
enterprise content.

## Overview

`content-intelligence` provides the ML-backed content understanding layer for
Dash. When documents are synced from connected data sources (Dropbox, Google
Drive, Confluence, etc.), the content intelligence pipeline processes them to
extract structured metadata — tags, summaries, and embeddings — that power
Dash's search relevance, content discovery, and smart recommendations.

### Key capabilities

- **Auto-tagging** — classifies documents into topic categories using an
  ONNX-optimized transformer model. Tags feed into search relevance boosting
  and the Dash content browser. OCR preprocessing handles scanned PDFs and
  images (CINT-1).
- **Smart summaries** — generates extractive and abstractive summaries for
  long documents. Extractive summaries pick the most informative sentences;
  abstractive summaries produce concise natural-language overviews (CINT-2).
- **Content recommendations** — suggests related documents based on embedding
  similarity. Uses sentence-transformers to generate dense embeddings, then
  finds nearest neighbors in the content graph.
- **Evaluation framework** — measures auto-tagging accuracy, summarization
  quality (ROUGE, BERTScore), and recommendation relevance. Tracks experiments
  via MLflow (CINT-4).

## Architecture

```
┌──────────────────┐     ┌──────────────────┐
│  Connector Sync  │────▶│  Kafka Consumer   │
│  (Kafka events)  │     │  (pipeline)       │
└──────────────────┘     └────────┬──────────┘
                                  │
                    ┌─────────────┼─────────────┐
                    ▼             ▼              ▼
           ┌──────────────┐ ┌──────────┐ ┌──────────────┐
           │  Auto-Tagger │ │ Summary  │ │ Recommender  │
           │  (ONNX)      │ │ Pipeline │ │ Engine       │
           └──────┬───────┘ └────┬─────┘ └──────┬───────┘
                  │              │               │
                  ▼              ▼               ▼
           ┌──────────────────────────────────────────┐
           │  ONNX Runtime + Redis Embedding Cache     │
           └──────────────────────────────────────────┘
                  │              │               │
                  ▼              ▼               ▼
           ┌──────────┐  ┌──────────┐    ┌──────────┐
           │  S3      │  │  Search  │    │  Content  │
           │  (models)│  │  Index   │    │  Graph    │
           └──────────┘  └──────────┘    └──────────┘
```

See [docs/architecture.md](docs/architecture.md) for the full design document.

## Quick start

```bash
git clone https://github.com/dash-evals/content-intelligence.git
cd content-intelligence
pip install -e ".[dev]"

# Run tests
pytest -v

# Start the API server (requires Redis)
REDIS_URL=redis://localhost:6379/0 \
MODEL_BUCKET=dash-models-prod \
uvicorn content_intelligence.api.routes:app --port 8001
```

### Environment variables

| Variable | Description | Default |
|---|---|---|
| `REDIS_URL` | Redis connection URL for embedding cache | `redis://localhost:6379/0` |
| `MODEL_BUCKET` | S3 bucket for ONNX model artifacts | `dash-models-prod` |
| `KAFKA_BROKERS` | Kafka broker addresses (comma-separated) | `localhost:9092` |
| `ONNX_EXECUTION_PROVIDER` | ONNX Runtime execution provider | `CPUExecutionProvider` |
| `MLFLOW_TRACKING_URI` | MLflow tracking server URL | `http://localhost:5000` |
| `VORTEX2_ENDPOINT` | Vortex2 metrics collector endpoint | `localhost:4317` |

## Project structure

```
src/content_intelligence/
├── config.py              # Dataclass-based configuration
├── tagging/
│   └── auto_tagger.py     # ONNX auto-tagging pipeline, OCR preprocessing
├── summarization/
│   └── summarizer.py      # Extractive + abstractive summarization
├── recommendations/
│   └── engine.py          # Content recommendation engine, embedding similarity
├── inference/
│   └── runtime.py         # ONNX Runtime wrapper, Redis embedding cache
├── evaluation/
│   └── framework.py       # Model evaluation, metrics, MLflow tracking
├── api/
│   └── routes.py          # FastAPI endpoints for tagging, summarization, recs
└── pipeline/
    └── kafka_consumer.py  # Kafka consumer for connector sync events
```

## Current work (Q2 2026)

- **Auto-tagging accuracy** — OCR preprocessing improved scanned PDF accuracy
  from ~65% to ~78% (CINT-1). Still below the 80% target for handwritten and
  low-resolution scans; exploring fine-tuned OCR models.
- **Smart summaries** — abstractive generation added for long documents (CINT-2).
  Evaluating quality with ROUGE-L and BERTScore on the Dash eval set.
- **Enterprise taxonomy** — building hierarchical content classification for
  enterprise verticals: legal, finance, engineering, HR (CINT-5).
- **Inference latency** — Redis cache warming fix reduced p99 spikes from 2s
  to 800ms (CINT-6). Targeting sub-500ms p99 with predictive cache warming.

## Contributors

- **Dev Kapoor** — auto-tagging and evaluation
- **Lisa Tanaka** — summarization pipeline
- **Nina Kowalski** — product requirements
- **Sam Adeyemi** — developer portal and API
