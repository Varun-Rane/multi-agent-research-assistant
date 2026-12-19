"""FAISS vector store wrapper with JSON metadata persistence (no unsafe pickle)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.rag.chunker import DocumentChunk
from src.rag.embeddings import EmbeddingProvider
from src.utils.logging_config import get_logger

logger = get_logger("rag.vector_store")


class FAISSVectorStore:
    """In-memory and disk-persisted FAISS cosine-similarity index."""

    def __init__(self, embedder: EmbeddingProvider) -> None:
        self.embedder = embedder
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[DocumentChunk] = []

    @property
    def size(self) -> int:
        return len(self.chunks)

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Embed and insert chunks into the FAISS index."""
        if not chunks:
            return 0

        vectors = self.embedder.embed_documents([c.text for c in chunks])
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Embedder returned unexpected vector shape.")

        faiss.normalize_L2(vectors)
        dim = int(vectors.shape[1])

        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)
        elif self.index.d != dim:
            raise ValueError(
                f"Embedding dimension mismatch: index={self.index.d}, incoming={dim}"
            )

        self.index.add(vectors)
        self.chunks.extend(chunks)
        logger.info("Indexed %d chunk(s) (total=%d).", len(chunks), len(self.chunks))
        return len(chunks)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
    ) -> list[tuple[DocumentChunk, float]]:
        """Return top-k matching chunks paired with cosine similarity scores."""
        if self.index is None or not self.chunks:
            return []

        q_vec = np.asarray(self.embedder.embed_query(query), dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(q_vec)

        k = min(max(1, top_k), len(self.chunks))
        scores, indices = self.index.search(q_vec, k)

        matches: list[tuple[DocumentChunk, float]] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0 or idx >= len(self.chunks):
                continue
            matches.append((self.chunks[int(idx)], round(float(score), 4)))
        return matches

    def save(self, directory: str | Path) -> Path:
        """Persist FAISS index and JSON chunk metadata to disk."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.index is None:
            raise ValueError("Cannot save an empty FAISSVectorStore.")

        faiss.write_index(self.index, str(out_dir / "index.faiss"))
        payload: list[dict[str, Any]] = [asdict(chunk) for chunk in self.chunks]
        (out_dir / "chunks.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("Saved FAISS index (%d chunks) to %s", len(self.chunks), out_dir)
        return out_dir

    @classmethod
    def load(
        cls, directory: str | Path, embedder: EmbeddingProvider
    ) -> FAISSVectorStore:
        """Load a previously saved FAISS index and chunk metadata."""
        in_dir = Path(directory)
        index_path = in_dir / "index.faiss"
        chunks_path = in_dir / "chunks.json"
        if not index_path.is_file() or not chunks_path.is_file():
            raise FileNotFoundError(
                f"Missing index.faiss or chunks.json in {in_dir}"
            )

        store = cls(embedder=embedder)
        store.index = faiss.read_index(str(index_path))
        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        store.chunks = [
            DocumentChunk(
                chunk_id=item["chunk_id"],
                text=item["text"],
                metadata=item.get("metadata", {}),
            )
            for item in raw_chunks
        ]
        return store
