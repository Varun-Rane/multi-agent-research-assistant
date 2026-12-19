"""Metadata-preserving recursive text chunker for RAG indexing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.loader import LoadedDocumentPage


@dataclass(frozen=True)
class DocumentChunk:
    """Chunked document span ready for embedding and vector indexing."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_pages(
    pages: list[LoadedDocumentPage],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Split loaded document pages into overlapping chunks while preserving provenance.

    Args:
        pages: Extracted document pages from :func:`src.rag.loader.load_document`.
        chunk_size: Target character length per chunk.
        chunk_overlap: Character overlap between adjacent chunks.

    Returns:
        Ordered list of :class:`DocumentChunk` objects with unique ``chunk_id``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size).")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[DocumentChunk] = []
    for page in pages:
        splits = splitter.split_text(page.text)
        file_name = str(page.metadata.get("file_name", "document"))
        page_num = int(page.metadata.get("page", 1))
        for idx, split in enumerate(splits, start=1):
            cleaned = split.strip()
            if not cleaned:
                continue
            chunk_id = f"{file_name}:p{page_num}:c{idx}"
            meta = dict(page.metadata)
            meta["chunk_index"] = idx
            meta["chunk_id"] = chunk_id
            chunks.append(DocumentChunk(chunk_id=chunk_id, text=cleaned, metadata=meta))

    return chunks
