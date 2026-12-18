# finlab

> 🇺🇸 English · [🇧🇷 Português](README.pt-BR.md)

A hands-on study project for **Retrieval-Augmented Generation (RAG)** applied to financial documents. finlab pulls SEC filings (10-K and 10-Q) from EDGAR, splits them into semantic chunks, indexes them in Qdrant with three types of embeddings, and exposes a hybrid search API with late-interaction re-ranking.

The aim is to learn by building. Each pipeline stage is small and easy to swap, so you can try different chunking, embedding, fusion and re-ranking strategies against real, dense and messy financial text.

---

## Why financial filings?

SEC filings are a good RAG test bed:

- **Long, structured documents.** They are split into numbered *Items* (1A Risk Factors, 7 MD&A, 8 Financial Statements…), so section-aware retrieval matters.
- **Domain vocabulary.** Terms like *EBITDA*, *goodwill impairment* and *foreign currency hedging* reward lexical (sparse) matching as well as semantic (dense) matching.
- **Repeated boilerplate.** Legal language repeats across sections and filings, which makes precise ranking hard.
- **Real questions with checkable answers.** "What are Apple's main supply-chain risks?" can be checked against the source text.
- **Free and public.** The EDGAR API needs no paid access.

## Study goals

| # | Goal | Where it lives |
|---|------|----------------|
| 1 | **Data acquisition:** fetch and parse real-world documents from a public source | `ingestion/utils/edgar_client.py` |
| 2 | **Semantic chunking:** go beyond fixed-size splits by clustering paragraphs by meaning (HDBSCAN) under a token budget | `ingestion/utils/semantic_chunker.py` |
| 3 | **Multi-vector indexing:** store dense, sparse (BM25) and ColBERT multi-vectors for the same chunk | `ingestion/create_collection.py`, `ingestion/ingestion.py` |
| 4 | **Hybrid retrieval:** combine dense and sparse results with Reciprocal Rank Fusion (RRF) | `api/services/search.py` |
| 5 | **Re-ranking:** re-score the fused candidates with ColBERT late interaction (MaxSim) | `api/services/search.py` |
| 6 | **Serving:** expose retrieval as a typed REST API | `api/` (FastAPI + Pydantic) |
| 7 | **Generation** *(next)*: feed the retrieved context to an LLM and return answers with citations | planned |
| 8 | **Evaluation** *(next)*: measure retrieval and answer quality | planned |

## Architecture

```
                 ┌──────────────────────── INGESTION (offline) ────────────────────────┐
                 │                                                                     │
  SEC EDGAR ──▶ EdgarClient ──▶ SemanticChunker ──▶ fastembed ──▶ Qdrant "financial"   │
  (10-K/10-Q)    items 1,1A,7…   MiniLM + HDBSCAN    • dense  (MiniLM, 384d)            │
                 + metadata      ≤ 300 tokens        • sparse (BM25)                    │
                                                     • colbert (ColBERTv2, 128d × N)    │
                 └─────────────────────────────────────────────────────────────────────┘

                 ┌──────────────────────────── QUERY (online) ─────────────────────────┐
                 │                                                                     │
  POST /search ─▶ embed query (dense + sparse + colbert)                               │
                 │                                                                     │
                 ├─▶ prefetch dense  top-20 ─┐                                         │
                 ├─▶ prefetch sparse top-20 ─┴─▶ RRF fusion top-15 ─▶ ColBERT MaxSim   │
                 │                                                    rerank top-k     │
                 └─▶ normalized scores + text + metadata ◀────────────────────────────┘
```

### Retrieval pipeline in detail

1. **Dense retrieval** (`all-MiniLM-L6-v2`, cosine) finds semantically similar passages, including paraphrases.
2. **Sparse retrieval** (`Qdrant/bm25`) finds exact keyword matches such as tickers, accounting terms and numbers.
3. **RRF fusion** merges the two ranked lists by rank position rather than raw score, so their different score scales don't need calibrating.
4. **ColBERT re-ranking** compares every query token embedding with every document token embedding (MaxSim). This is more precise than a single vector and cheaper than a cross-encoder. It runs on the fused candidates only.
5. **Score normalization** divides each score by the top score, so results are on a 0–1 scale relative to the best match.

All three steps run in **one Qdrant `query_points` call** using nested `prefetch`.

### Semantic chunking in detail

`SemanticChunker` does more than split every N tokens:

1. It drops short lines (≤ 10 words), which removes headers, page artifacts and table fragments.
2. It embeds each paragraph with MiniLM.
3. It clusters the paragraphs with **HDBSCAN**. Paragraphs about the same topic end up together even when they are far apart in the document.
4. It packs each cluster into chunks of at most `max_tokens` tokens (300 by default).
5. Paragraphs HDBSCAN can't place (noise) are re-clustered with a smaller minimum cluster size. Any left after that become single-paragraph chunks.

> **Study note:** clustering groups paragraphs by meaning, not by position. A chunk can mix paragraphs from different parts of the filing, which helps topical recall but can lose local context. Comparing this against sequential or sliding-window chunking is a good experiment.

## Tech stack

| Layer | Tooling |
|-------|---------|
| Data source | [edgartools](https://github.com/dgunning/edgartools) (SEC EDGAR) |
| Chunking | sentence-transformers, HDBSCAN, HF tokenizers |
| Embeddings | [fastembed](https://github.com/qdrant/fastembed): MiniLM (dense), BM25 (sparse), ColBERTv2 (late interaction) |
| Vector DB | [Qdrant](https://qdrant.tech/) (named vectors, sparse vectors, multivector, nested prefetch) |
| API | FastAPI, Pydantic v2, pydantic-settings, Uvicorn |
| Tooling | Python 3.12, [uv](https://github.com/astral-sh/uv) |

## Project layout

```
finlab/
├── ingestion/
│   ├── create_collection.py   # creates the Qdrant collection (dense + sparse + colbert)
│   ├── ingestion.py           # EDGAR → chunks → embeddings → Qdrant
│   ├── test-query.py          # standalone hybrid query script
│   └── utils/
│       ├── edgar_client.py    # fetches the latest filing and extracts selected Items
│       └── semantic_chunker.py
└── api/
    ├── main.py                # FastAPI app: GET /, POST /search
    ├── config/settings.py     # env-based settings
    ├── models/search.py       # request/response schemas
    └── services/
        ├── embeddings.py      # query embedding (3 models)
        └── search.py          # hybrid search + rerank
```

## Getting started

### 1. Prerequisites

- Python 3.12+ and `uv`
- A Qdrant instance: Qdrant Cloud, or locally with `docker run -p 6333:6333 qdrant/qdrant`
- An email address for the EDGAR `User-Agent`. SEC requires one.

### 2. Install

```bash
uv sync
# ingestion-only dependencies (not yet declared in pyproject.toml):
uv add edgartools hdbscan sentence-transformers transformers
```

### 3. Configure

Create a `.env` file in **both** `api/` and `ingestion/`, or symlink one to the other. The ingestion scripts call `load_dotenv()`, and the API reads `.env` from the directory it runs in.

```dotenv
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
EDGAR_IDENTITY_EMAIL=you@example.com
```

### 4. Ingest

```bash
cd ingestion
uv run python create_collection.py   # once
uv run python ingestion.py           # AAPL latest 10-K + 10-Q
uv run python test-query.py          # sanity check
```

### 5. Serve

```bash
cd api
uv run uvicorn main:app --reload
```

```bash
curl -X POST localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "what are the main financial risks?", "limit": 3}'
```

Interactive docs are at `http://localhost:8000/docs`.
