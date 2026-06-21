# Grounded

**Role-aware RAG with cited answers.** Grounded answers natural-language questions over a curated documentation corpus — every answer constrained to retrieved source chunks, with an access-control gate and an extractive fallback. Built with FastAPI, FAISS, and an OpenAI-compatible LLM (works with OpenAI **or** local Ollama).

## What it does

Ingest a manifest of real developer docs (FastAPI / Pydantic), then ask questions through an API. The service:
1. downloads + chunks the corpus,
2. embeds each chunk and builds a **persisted FAISS index**,
3. on a question, retrieves the top-k chunks and **filters them by the caller's role** (public vs internal),
4. generates an answer constrained to that context, returning the **sources**, a **confidence** signal, and **latency**.

If generation fails, it falls back to the most relevant snippet — the API always answers.

## Architecture

```
POST /ingest ─▶ download corpus ─▶ chunk ─▶ embed ─▶ FAISS index (persisted)

POST /ask ─▶ embed question ─▶ FAISS top-k ─▶ role gate ─▶ LLM (grounded)
          ─▶ { answer, sources, confidence, latency_ms }
```

| Module | Responsibility |
|---|---|
| `app/services/corpus.py` | download + load the manifest docs |
| `app/services/chunking.py` | overlapping character-window chunking |
| `app/services/embeddings.py` | OpenAI-compatible embeddings (L2-normalized) |
| `app/services/vector_store.py` | FAISS index + chunk metadata, save/load |
| `app/services/retrieval.py` | query → search → **role filter** |
| `app/services/generate.py` | grounded answer + extractive fallback |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Pick a provider (OpenAI-compatible)

| Provider | Environment |
|---|---|
| **Local Ollama** (default, free) | `EKA_OLLAMA_HOST=http://127.0.0.1:11434` · `EKA_EMBEDDING_MODEL=nomic-embed-text` · `EKA_CHAT_MODEL=llama3.1:8b` |
| **OpenAI** | `EKA_LLM_BASE_URL=https://api.openai.com/v1` · `EKA_API_KEY=sk-...` · `EKA_EMBEDDING_MODEL=text-embedding-3-small` · `EKA_CHAT_MODEL=gpt-4o-mini` |

### Use it

```bash
# 1) build the index (downloads corpus, chunks, embeds, persists FAISS)
curl -X POST localhost:8000/ingest -H 'content-type: application/json' -d '{"force": false}'

# 2) ask, as a public user
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How do path parameters work in FastAPI?", "top_k": 3, "user_role": "public"}'
```

## Role-aware retrieval

Each corpus doc carries a `minimum_role` (`public` / `internal`) in the manifest. With `EKA_ROLE_GATE_ENABLED=true` (default), a `public` caller never receives chunks from `internal` docs — the gate runs *after* retrieval, so restricted context can't leak into an answer. Set `user_role: "internal"` to see everything.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness + config/corpus status |
| `GET` | `/ready` | Whether the index has been ingested |
| `POST` | `/ingest` | Build/rebuild the FAISS index |
| `POST` | `/ask` | Retrieve + answer with sources |

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Unit tests cover chunking, the FAISS store (build / search / persist), and the role gate — no API key or network required. CI runs ruff + the suite on every push.

## Configuration (env)

`EKA_CHUNK_SIZE` · `EKA_CHUNK_OVERLAP` · `EKA_EMBEDDING_MODEL` · `EKA_CHAT_MODEL` · `EKA_OLLAMA_HOST` · `EKA_LLM_BASE_URL` · `EKA_API_KEY` · `EKA_RETRIEVER_TYPE` · `EKA_ROLE_GATE_ENABLED` · `EKA_MANIFEST_PATH`

## Tech stack

FastAPI · FAISS · NumPy · OpenAI-compatible LLM/embeddings · Docker · pytest · GitHub Actions

## License

MIT — see [LICENSE](LICENSE).
