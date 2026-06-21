from __future__ import annotations

from app.services.corpus import download_corpus, load_manifest


def main() -> int:
    manifest = load_manifest()
    print(f"Manifest documents: {len(manifest)}")
    downloaded = download_corpus(force=False)
    print(f"Downloaded {downloaded} new file(s) into data/raw.")
    print("Next: run the API and POST /ingest to build the vector index.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
