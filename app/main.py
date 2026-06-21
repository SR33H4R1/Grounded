from __future__ import annotations

from fastapi import FastAPI

from app.api.routes import router
from app.core.logging import configure_logging

configure_logging()

app = FastAPI(
    title="Grounded",
    version="1.0.0",
    description="Role-aware RAG with cited answers, over real developer documentation.",
)
app.include_router(router)
