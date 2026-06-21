from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from app.core.config import get_settings


def load_manifest() -> list[dict]:
    settings = get_settings()
    return json.loads(Path(settings.manifest_path).read_text(encoding="utf-8"))


def download_corpus(force: bool = False) -> int:
    """Fetch the manifest-defined docs into the raw dir. Returns count downloaded."""
    settings = get_settings()
    raw_dir = Path(settings.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    for item in load_manifest():
        target = raw_dir / item["filename"]
        if target.exists() and not force:
            continue
        with urllib.request.urlopen(item["url"], timeout=30) as response:  # noqa: S310 (trusted manifest URLs)
            target.write_bytes(response.read())
        downloaded += 1
    return downloaded


def load_documents() -> list[tuple[str, str, str]]:
    """Return (filename, minimum_role, text) for each manifest doc present on disk."""
    settings = get_settings()
    raw_dir = Path(settings.raw_dir)
    documents: list[tuple[str, str, str]] = []
    for item in load_manifest():
        path = raw_dir / item["filename"]
        if path.exists():
            text = path.read_text(encoding="utf-8", errors="ignore")
            documents.append((item["filename"], item.get("minimum_role", "public"), text))
    return documents
