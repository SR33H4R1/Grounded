from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException

from app.core.config import count_manifest_entries, get_settings
from app.schemas.api import (
    AskRequest,
    AskResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
)
from app.services.generate import generate_answer
from app.services.ingest import run_ingest
from app.services.retrieval import index_exists, reset_store_cache, retrieve

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        service="grounded",
        version="1.0.0",
        corpus_document_count=count_manifest_entries(),
        retriever_type=settings.retriever_type,
        generation_mode=settings.generation_mode,
        role_gate_enabled=settings.role_gate_enabled,
    )


@router.get("/ready")
def ready() -> dict[str, object]:
    ingested = index_exists()
    return {"status": "ready" if ingested else "not_ingested", "ingested": ingested}


@router.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    try:
        result = run_ingest(force=request.force)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ingestion failed: {exc}") from exc
    reset_store_cache()
    return IngestResponse(**result)


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if not index_exists():
        raise HTTPException(status_code=409, detail="Corpus not ingested yet. Call POST /ingest first.")

    start = time.perf_counter()
    results = retrieve(request.question, request.top_k, request.user_role)
    if not results:
        return AskResponse(
            answer="I don't have information on that in the available documents.",
            sources=[],
            confidence="low",
            latency_ms=int((time.perf_counter() - start) * 1000),
        )

    contexts = [chunk["text"] for chunk, _ in results]
    sources = list(dict.fromkeys(chunk["source"] for chunk, _ in results))
    answer, confidence = generate_answer(request.question, contexts, top_score=results[0][1])
    return AskResponse(
        answer=answer,
        sources=sources,
        confidence=confidence,
        latency_ms=int((time.perf_counter() - start) * 1000),
    )
