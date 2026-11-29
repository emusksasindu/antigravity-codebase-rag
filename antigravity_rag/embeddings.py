from typing import List
import numpy as np

from .config import RAGConfig


class EmbeddingProvider:
    """
    Zero-Vector Pure CPU/RAM Engine Stub.
    Replaces heavy ONNX/DirectML/FastEmbed GPU vector models with instantaneous
    in-memory AST + Call-Graph + BM25 + Stage-2 Structural Reranking (0ms startup, zero GPU locks).
    """

    def __init__(self, config: RAGConfig):
        self.config = config
        self._backend = "ast_bm25_ram"
        self._active_device = "CPU/RAM (Zero-Vector AST + BM25 Graph Engine)"

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def active_device(self) -> str:
        return self._active_device

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """No-op stub for backwards compatibility."""
        return np.empty((len(texts), 0), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """No-op stub for backwards compatibility."""
        return np.empty((0,), dtype=np.float32)
