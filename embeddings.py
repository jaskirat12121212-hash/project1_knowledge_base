import threading

import numpy as np

from app import config

_model = None
_lock = threading.Lock()


def _get_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """Returns an (n, dim) float32 array of L2-normalised vectors."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    vecs = _get_model().encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        batch_size=32,
    )
    return np.asarray(vecs, dtype=np.float32)
