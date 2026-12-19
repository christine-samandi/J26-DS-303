"""Dense vector index over the regulation chunks (ChromaDB + sentence-transformers).

    python -m vector_store.index            # embed every chunk into .chroma/ (only new ones)
    python -m vector_store.index --rebuild  # embed everything again

Each chunk's text is embedded once and stored in ChromaDB (C3_CHROMA_DIR, default .chroma/), one
collection per embedding model. Retrieval loads the vectors into memory (a few thousand chunks)
and compares a question with every chunk by cosine similarity, so the graph decides WHICH chunks
can answer and the vectors only say how close each one is in meaning.

The model is C3_EMBEDDING_MODEL (default below). Without the `vector` extras or without a built
index, retrieval falls back to text matching alone (`VectorIndex.load` returns None).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"  # measured better than bge-small (hybrid_ablation)
# models trained with an instruction for the question side (none for the passages)
QUERY_PREFIX = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}
BATCH = 32


def model_name() -> str:
    return os.getenv("C3_EMBEDDING_MODEL", DEFAULT_MODEL)


def _collection_name(model: str) -> str:
    """ChromaDB names: 3-63 characters, letters, digits, '.', '_' and '-'."""
    return ("c3_chunks__" + re.sub(r"[^A-Za-z0-9._-]+", "_", model))[:63].rstrip("._-")


def _fingerprint(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).encode("utf-8")).hexdigest()


@lru_cache(maxsize=2)
def _encoder(model: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model, device="cpu")


@lru_cache(maxsize=64)
def _embed_query(model: str, text: str):
    prefix = QUERY_PREFIX.get(model, "")
    return _encoder(model).encode([prefix + text], normalize_embeddings=True)[0]


@dataclass
class VectorIndex:
    """Normalised chunk vectors in memory; cosine similarity is a dot product."""

    model: str
    ids: list[str]
    matrix: object  # numpy array, one row per chunk, unit length

    def __post_init__(self):
        self.row = {cid: i for i, cid in enumerate(self.ids)}
        self._cache: dict[str, dict[str, float]] = {}
        self._texts: dict[str, object] = {}  # other texts embedded on demand (rule wordings)

    def embed_query(self, text: str):
        return _embed_query(self.model, text)

    def similarity(self, query: str) -> dict[str, float]:
        """chunk_id -> cosine similarity with the question (every chunk in the index)."""
        if query not in self._cache:
            scores = self.matrix @ self.embed_query(query)
            self._cache = {query: dict(zip(self.ids, (float(s) for s in scores), strict=True))}
        return self._cache[query]

    def text_similarity(self, query: str, texts: list[str]) -> list[float]:
        """Cosine similarity of the question with each text (embedded once, then cached)."""
        new = [t for t in dict.fromkeys(texts) if t not in self._texts]
        if new:
            vectors = _encoder(self.model).encode(new, normalize_embeddings=True)
            self._texts.update(zip(new, vectors, strict=True))
        q = self.embed_query(query)
        return [float(self._texts[t] @ q) for t in texts]

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        sims = self.similarity(query)
        return sorted(sims.items(), key=lambda x: -x[1])[:k]

    @classmethod
    def load(cls, chroma_dir: Path | None = None, model: str | None = None) -> VectorIndex | None:
        """The stored vectors, or None when the extras are missing or the index is not built."""
        try:
            import chromadb
            import numpy as np
        except ImportError:
            return None
        from c3_common.config import get_settings

        model = model or model_name()
        path = Path(chroma_dir or get_settings().chroma_dir)
        if not path.exists():
            return None
        client = chromadb.PersistentClient(path=str(path))
        try:
            col = client.get_collection(_collection_name(model))
        except Exception:  # noqa: BLE001 - not built for this model
            return None
        got = col.get(include=["embeddings"])
        if not got["ids"]:
            return None
        return cls(model, list(got["ids"]), np.asarray(got["embeddings"], dtype="float32"))


def build(chunks: list[dict], chroma_dir: Path | None = None, model: str | None = None,
          rebuild: bool = False) -> dict:  # fmt: skip
    """Embed the chunks that are new or changed, delete those no longer in the corpus."""
    import chromadb

    from c3_common.config import get_settings

    model = model or model_name()
    path = Path(chroma_dir or get_settings().chroma_dir)
    path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(path))
    name = _collection_name(model)
    if rebuild:
        try:
            client.delete_collection(name)
        except Exception:  # noqa: BLE001 - nothing to delete
            pass
    col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine",
                                                          "model": model})  # fmt: skip
    stored = col.get(include=["metadatas"])
    pairs = zip(stored["ids"], stored["metadatas"], strict=True)
    have = {cid: (m or {}).get("fingerprint") for cid, m in pairs}
    wanted = {c["chunk_id"]: c for c in chunks}
    todo = [c for cid, c in wanted.items() if have.get(cid) != _fingerprint(c["text"])]
    gone = [cid for cid in have if cid not in wanted]
    if gone:
        col.delete(ids=gone)
    encoder = _encoder(model) if todo else None
    for i in range(0, len(todo), BATCH):
        batch = todo[i : i + BATCH]
        vectors = encoder.encode([c["text"] for c in batch], normalize_embeddings=True)
        col.upsert(
            ids=[c["chunk_id"] for c in batch],
            embeddings=[v.tolist() for v in vectors],
            documents=[c["text"] for c in batch],
            metadatas=[{"document_id": c["document_id"], "fingerprint": _fingerprint(c["text"]),
                        "section": c.get("section") or "", "schedule": c.get("schedule") or ""}
                       for c in batch],
        )  # fmt: skip
    return {"model": model, "collection": name, "embedded": len(todo), "deleted": len(gone),
            "total": col.count()}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    from c3_common.config import get_settings
    from entity_recognition.chunking import load_chunks

    parser = argparse.ArgumentParser(description="Embed the regulation chunks into ChromaDB.")
    parser.add_argument("--rebuild", action="store_true", help="embed every chunk again")
    parser.add_argument("--model", default=None, help=f"default: C3_EMBEDDING_MODEL or "
                                                      f"{DEFAULT_MODEL}")  # fmt: skip
    args = parser.parse_args(argv)
    chunks = [c.to_dict() for c in load_chunks(get_settings().processed_dir)]
    if not chunks:
        print("No chunks. Run: python -m data_collection.parse")
        return 1
    out = build(chunks, model=args.model, rebuild=args.rebuild)
    print(f"{out['model']}: {out['embedded']} chunks embedded, {out['deleted']} removed, "
          f"{out['total']} in collection {out['collection']}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
