"""Lightweight Sentence Transformers embedding wrapper with replaceable protocol."""

from __future__ import annotations

import os
from typing import Protocol

import numpy as np

from src.utils.logging_config import get_logger

logger = get_logger("rag.embeddings")

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


class EmbeddingProvider(Protocol):
    """Protocol for text embedding backends."""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        ...

    def embed_query(self, query: str) -> np.ndarray:
        ...


class SentenceTransformerEmbeddings:
    """Lazy-loading Sentence Transformers wrapper optimized for 8 GB RAM laptops."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        *,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL
        )
        self.device = device or os.getenv("EMBEDDING_DEVICE", "cpu")
        self.normalize = normalize
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "Loading embedding model '%s' on device='%s'.",
                self.model_name,
                self.device,
            )
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        model = self._get_model()
        vector = model.encode(
            [query],
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vector[0], dtype=np.float32)
