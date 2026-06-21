from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    corpus_document_count: int
    retriever_type: str
    generation_mode: str
    role_gate_enabled: bool


class IngestRequest(BaseModel):
    """Planned v1 request model for POST /ingest."""

    force: bool = Field(default=False, description="Rebuild the processed corpus even if it already exists.")


class IngestResponse(BaseModel):
    """Planned v1 response model for POST /ingest."""

    document_count: int
    chunk_count: int
    retriever_type: str
    persisted_path: str


class AskRequest(BaseModel):
    """Planned v1 request model for POST /ask."""

    question: str = Field(min_length=3)
    top_k: int = Field(default=3, ge=1, le=8)
    user_role: str = Field(default="public")


class AskResponse(BaseModel):
    """Planned v1 response model for POST /ask."""

    answer: str
    sources: list[str]
    confidence: str
    latency_ms: int
