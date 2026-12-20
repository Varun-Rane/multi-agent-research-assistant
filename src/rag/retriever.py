"""High-level RAG document ingestion and metadata-preserving retrieval."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.rag.chunker import DocumentChunk, chunk_pages
from src.rag.embeddings import EmbeddingProvider, SentenceTransformerEmbeddings
from src.rag.loader import load_document
from src.rag.vector_store import FAISSVectorStore
from src.utils.logging_config import get_logger

logger = get_logger("rag.retriever")


class DocumentRetriever:
    """Coordinates document loading, chunking, FAISS indexing, and citation retrieval."""

    def __init__(
        self,
        embedder: EmbeddingProvider | None = None,
        *,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ) -> None:
        self.embedder: EmbeddingProvider = embedder or SentenceTransformerEmbeddings()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.store = FAISSVectorStore(embedder=self.embedder)

    def ingest_files(self, file_paths: Sequence[str | Path]) -> dict[str, Any]:
        """Load, chunk, and index multiple uploaded documents."""
        indexed_files: list[str] = []
        failed_files: list[dict[str, str]] = []
        total_chunks = 0

        for path in file_paths:
            try:
                pages = load_document(path)
                chunks: list[DocumentChunk] = chunk_pages(
                    pages,
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                )
                added = self.store.add_chunks(chunks)
                total_chunks += added
                indexed_files.append(Path(path).name)
            except Exception as exc:
                logger.warning("Failed ingesting %s (%s).", Path(path).name, type(exc).__name__)
                failed_files.append({"file": Path(path).name, "error": type(exc).__name__})

        return {
            "indexed_files": indexed_files,
            "failed_files": failed_files,
            "chunks_added": total_chunks,
            "total_indexed_chunks": self.store.size,
        }

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant document chunks with filename and page references."""
        if self.store.size == 0 or not query.strip():
            return []

        matches = self.store.search(query, top_k=top_k)
        results: list[dict[str, Any]] = []
        for chunk, score in matches:
            if score < min_score:
                continue
            file_name = chunk.metadata.get("file_name", "unknown")
            page = chunk.metadata.get("page", 1)
            source_id = f"doc_{chunk.chunk_id}"
            results.append(
                {
                    "source_id": source_id,
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "score": score,
                    "file_name": file_name,
                    "page": page,
                    "source": {
                        "source_id": source_id,
                        "title": f"{file_name} (p. {page})",
                        "file_path": chunk.metadata.get("file_path", ""),
                        "page": page,
                        "type": "document",
                    },
                }
            )
        return results
