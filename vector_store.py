"""VectorStore: chunk embedding + FAISS L2 vector index."""

import threading
from typing import Any, Optional

import faiss
import numpy as np

EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384


class VectorStore:
    """
    Stores text chunks and performs similarity search over their embeddings.

    `embedder` must expose:
      - `.encode(list[str]) -> np.ndarray of shape (n, dim), float32`
      - `.dim -> int` (or a default dim passed to the constructor)

    If no embedder is supplied, a SentenceTransformer(EMBED_MODEL) is used.
    """

    def __init__(self, dim: Optional[int] = None, embedder: Optional[Any] = None):
        if embedder is None:
            from sentence_transformers import SentenceTransformer

            embedder = SentenceTransformer(EMBED_MODEL)
        self.embedder = embedder
        self.dim = dim if dim is not None else getattr(embedder, "dim", EMBED_DIM)
        self.chunks: list[str] = []
        self.index = faiss.IndexFlatL2(self.dim)
        # Serializes build_index and search so a query can never pair the
        # freshly swapped chunks list with the previous FAISS index (or vice
        # versa) on a threaded server.
        self._lock = threading.RLock()

    def build_index(self, chunks: list[str]) -> None:
        """Embed `chunks` and replace the current index with a fresh one."""
        with self._lock:
            self.chunks = list(chunks)
            self.index = faiss.IndexFlatL2(self.dim)
            if self.chunks:
                vectors = np.ascontiguousarray(self.embedder.encode(self.chunks), dtype=np.float32)
                self.index.add(vectors)

    def size(self) -> int:
        """Number of chunks currently indexed."""
        with self._lock:
            return len(self.chunks)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Return the top-k chunks most similar to `query`.

        Each result is {"text": str, "index": int, "score": float}
        where score = 1 / (1 + L2_distance) so higher is more similar.
        Returns [] when the store is empty.
        """
        with self._lock:
            if not self.chunks:
                return []
            qvec = np.ascontiguousarray(self.embedder.encode([query]), dtype=np.float32)
            k = min(top_k, len(self.chunks))
            distances, indices = self.index.search(qvec, k)
            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx == -1:
                    continue
                results.append(
                    {
                        "text": self.chunks[int(idx)],
                        "index": int(idx),
                        "score": float(1.0 / (1.0 + dist)),
                    }
                )
            return results
