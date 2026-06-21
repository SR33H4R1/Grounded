from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Chunking
    chunk_size: int = int(os.getenv("EKA_CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("EKA_CHUNK_OVERLAP", "120"))

    # Models — OpenAI-compatible (OpenAI, local Ollama, or any compatible gateway)
    embedding_model: str = os.getenv("EKA_EMBEDDING_MODEL", "nomic-embed-text")
    chat_model: str = os.getenv("EKA_CHAT_MODEL", "llama3.1:8b")
    ollama_host: str = os.getenv("EKA_OLLAMA_HOST", "http://127.0.0.1:11434")
    llm_base_url: str = os.getenv("EKA_LLM_BASE_URL", "")
    api_key: str = os.getenv("EKA_API_KEY", "ollama")
    request_timeout: float = float(os.getenv("EKA_REQUEST_TIMEOUT", "60"))
    max_tokens: int = int(os.getenv("EKA_MAX_TOKENS", "512"))

    # Retrieval / generation
    retriever_type: str = os.getenv("EKA_RETRIEVER_TYPE", "vector")
    generation_mode: str = os.getenv("EKA_GENERATION_MODE", "local-first")
    role_gate_enabled: bool = os.getenv("EKA_ROLE_GATE_ENABLED", "true").lower() == "true"

    # Paths
    manifest_path: str = os.getenv("EKA_MANIFEST_PATH", "data/corpus_manifest.json")
    raw_dir: str = os.getenv("EKA_RAW_DIR", "data/raw")
    processed_dir: str = os.getenv("EKA_PROCESSED_DIR", "data/processed")
    logs_dir: str = os.getenv("EKA_LOGS_DIR", "logs")

    @property
    def resolved_base_url(self) -> str:
        """OpenAI-compatible endpoint: explicit base URL, else the Ollama /v1 shim."""
        return self.llm_base_url or f"{self.ollama_host.rstrip('/')}/v1"

    @property
    def index_path(self) -> str:
        return str(Path(self.processed_dir) / "index.faiss")

    @property
    def chunks_path(self) -> str:
        return str(Path(self.processed_dir) / "chunks.json")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def count_manifest_entries() -> int:
    manifest_path = Path(get_settings().manifest_path)
    if not manifest_path.exists():
        return 0
    return len(json.loads(manifest_path.read_text(encoding="utf-8")))
