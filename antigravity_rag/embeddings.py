import os
from typing import List, Optional
import numpy as np

from .config import RAGConfig


class EmbeddingProvider:
    """
    High-performance vector embeddings engine balancing GPU acceleration
    (RTX 3050 via DirectML/CUDA) and CPU with automatic progressive fallback.
    Caches loaded ONNX/FastEmbed sessions per (model_name, providers) to prevent
    redundant model loads and DirectML GPU session exhaustion.
    """

    _MODEL_CACHE: dict = {}

    def __init__(self, config: RAGConfig):
        self.config = config
        self._local_model = None
        self._genai_client = None
        self._backend = "fastembed"
        self._active_device = "CPU"
        self._providers = ["CPUExecutionProvider"]
        self._init_backend()

    def _detect_hardware_providers(self) -> List[str]:
        """Detects available hardware acceleration providers (DirectML/CUDA/CPU)."""
        try:
            import onnxruntime as ort
            available = ort.get_available_providers()
        except Exception:
            return ["CPUExecutionProvider"]

        target_providers: List[str] = []

        # If user explicitly requested CPU only
        if self.config.device.lower() == "cpu":
            return ["CPUExecutionProvider"]

        # 1. DirectML (DirectX 12 hardware acceleration for NVIDIA GeForce RTX 3050)
        if "DmlExecutionProvider" in available:
            target_providers.append("DmlExecutionProvider")

        # 2. CUDA Execution Provider if present
        if "CUDAExecutionProvider" in available:
            target_providers.append("CUDAExecutionProvider")

        # Always include CPU as reliable fallback
        target_providers.append("CPUExecutionProvider")
        return target_providers

    def _init_backend(self):
        # Optional Google GenAI API fallback
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if os.environ.get("USE_GENAI_EMBEDDINGS") == "1" and api_key:
            try:
                from google import genai
                self._genai_client = genai.Client(api_key=api_key)
                self._backend = "genai"
                self._active_device = "Google GenAI API"
                return
            except Exception:
                pass

        # FastEmbed with GPU/CPU Provider Chain (with process-wide singleton session cache)
        try:
            from fastembed import TextEmbedding
            self._providers = self._detect_hardware_providers()
            cache_key = (self.config.embedding_model_name, tuple(self._providers))

            if cache_key not in self._MODEL_CACHE:
                self._MODEL_CACHE[cache_key] = TextEmbedding(
                    model_name=self.config.embedding_model_name,
                    providers=self._providers,
                )
            self._local_model = self._MODEL_CACHE[cache_key]
            self._backend = "fastembed"

            if "DmlExecutionProvider" in self._providers:
                self._active_device = "NVIDIA RTX 3050 (DirectML GPU)"
            elif "CUDAExecutionProvider" in self._providers:
                self._active_device = "NVIDIA RTX 3050 (CUDA GPU)"
            else:
                self._active_device = "CPU (Optimized SIMD)"

        except Exception as e:
            # Graceful fallback to pure CPU if GPU provider init fails
            try:
                from fastembed import TextEmbedding
                self._providers = ["CPUExecutionProvider"]
                cpu_key = (self.config.embedding_model_name, tuple(self._providers))
                if cpu_key not in self._MODEL_CACHE:
                    self._MODEL_CACHE[cpu_key] = TextEmbedding(
                        model_name=self.config.embedding_model_name,
                        providers=self._providers,
                    )
                self._local_model = self._MODEL_CACHE[cpu_key]
                self._backend = "fastembed"
                self._active_device = "CPU (Fallback)"
            except Exception as final_e:
                raise RuntimeError(f"Failed to initialize FastEmbed: {final_e}") from e

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def active_device(self) -> str:
        return self._active_device

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embeds a batch of texts and returns an L2-normalized numpy array of shape (N, D)."""
        if not texts:
            return np.empty((0, self.config.embedding_dim), dtype=np.float32)

        if self._backend == "fastembed":
            try:
                raw_embeddings = list(self._local_model.embed(texts, batch_size=self.config.batch_size))
            except Exception:
                # If GPU ran out of memory or encountered a device error, retry with CPU fallback
                from fastembed import TextEmbedding
                self._local_model = TextEmbedding(
                    model_name=self.config.embedding_model_name,
                    providers=["CPUExecutionProvider"],
                )
                self._active_device = "CPU (Fallback)"
                raw_embeddings = list(self._local_model.embed(texts, batch_size=self.config.batch_size))

            arr = np.array(raw_embeddings, dtype=np.float32)
            # Normalize vectors to unit length so dot product == cosine similarity
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1e-12
            return arr / norms

        elif self._backend == "genai":
            embeddings_list = []
            for i in range(0, len(texts), self.config.batch_size):
                batch = texts[i : i + self.config.batch_size]
                response = self._genai_client.models.embed_content(
                    model="text-embedding-004",
                    contents=batch,
                )
                for item in response.embeddings:
                    embeddings_list.append(item.values)
            arr = np.array(embeddings_list, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1e-12
            return arr / norms

        else:
            raise ValueError(f"Unknown embedding backend: {self._backend}")

    def embed_query(self, query: str) -> np.ndarray:
        """Embeds a single query string and returns an L2-normalized numpy array of shape (D,)."""
        vecs = self.embed_texts([query])
        return vecs[0]
