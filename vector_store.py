import json
import threading

import numpy as np

from app import config

VEC_FILE = config.STORE_DIR / "vectors.npy"
META_FILE = config.STORE_DIR / "chunks.json"


class VectorStore:
    """Tiny persistent cosine-similarity store (numpy + json)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._chunks: list[dict] = []
        self._load()

    def _load(self):
        if VEC_FILE.exists() and META_FILE.exists():
            try:
                vectors = np.load(VEC_FILE)
                chunks = json.loads(META_FILE.read_text(encoding="utf-8"))
                if len(chunks) == len(vectors):
                    self._vectors, self._chunks = vectors, chunks
            except Exception as exc:  # corrupt files -> start empty, but say so
                print(f"[vector_store] could not load saved index: {exc}")

    def _save(self):
        np.save(VEC_FILE, self._vectors)
        META_FILE.write_text(json.dumps(self._chunks, ensure_ascii=False), encoding="utf-8")

    def count(self) -> int:
        return len(self._chunks)

    def sources(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self._chunks:
            out[c["source"]] = out.get(c["source"], 0) + 1
        return out

    def add(self, chunks: list[dict], vectors: np.ndarray):
        if len(chunks) == 0:
            return
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        with self._lock:
            if len(self._chunks) == 0:
                self._vectors = vectors.astype(np.float32)
            else:
                if vectors.shape[1] != self._vectors.shape[1]:
                    raise ValueError(
                        "Embedding size changed (different embedding model). "
                        "Call POST /reset and ingest again."
                    )
                self._vectors = np.vstack([self._vectors, vectors.astype(np.float32)])
            self._chunks.extend(chunks)
            self._save()

    def delete_source(self, source: str) -> int:
        with self._lock:
            keep = [i for i, c in enumerate(self._chunks) if c["source"] != source]
            removed = len(self._chunks) - len(keep)
            if removed:
                self._chunks = [self._chunks[i] for i in keep]
                self._vectors = (
                    self._vectors[keep] if keep else np.zeros((0, 0), dtype=np.float32)
                )
                self._save()
            return removed

    def clear(self):
        with self._lock:
            self._vectors = np.zeros((0, 0), dtype=np.float32)
            self._chunks = []
            self._save()

    def search(self, query_vec: np.ndarray, k: int, min_score: float) -> list[dict]:
        with self._lock:
            if not self._chunks:
                return []
            if query_vec.shape[-1] != self._vectors.shape[1]:
                raise ValueError(
                    "Embedding size mismatch with stored index. Call POST /reset and ingest again."
                )
            scores = self._vectors @ query_vec.reshape(-1)
            order = np.argsort(-scores)[: max(1, k)]
            return [
                {**self._chunks[i], "score": float(scores[i])}
                for i in order
                if scores[i] >= min_score
            ]


store = VectorStore()
