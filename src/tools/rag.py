"""Document search in four steps: read pages, split text, embed chunks and query FAISS."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.tools.document_tools import (
    ALLOWED_DOCUMENT_EXTENSIONS,
    DocumentValidationError,
    validate_uploaded_file,
)


@dataclass
class LoadedDocumentPage:
    text: str
    metadata: dict


def load_document(file_path: str | Path) -> list[LoadedDocumentPage]:
    """Keep the original page numbers, including gaps from empty PDF pages."""
    path = validate_uploaded_file(file_path, allowed_extensions=ALLOWED_DOCUMENT_EXTENSIONS)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            with pymupdf.open(path) as pdf:
                texts = [page.get_text("text").strip() for page in pdf]
        except Exception as exc:
            raise DocumentValidationError(f"Failed to parse {path.name}") from exc
    else:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="latin-1")
        texts = [text.strip()]

    pages = []
    for number, text in enumerate(texts, 1):
        if text:
            metadata = {
                "file_name": path.name,
                "file_path": str(path),
                "file_type": suffix[1:],
                "page": number,
                "total_pages": len(texts),
            }
            pages.append(LoadedDocumentPage(text, metadata))
    return pages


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
    """Split each page separately so every chunk has one citation."""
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


@lru_cache(maxsize=1)
def _load_model(name: str, device: str):
    """Reuse just the embedding model across questions. Each search has its own index."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device)


class SentenceTransformerEmbeddings:
    def __init__(self, model_name=None, device=None, *, normalize=True):
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5")
        self.device = device or os.getenv("EMBEDDING_DEVICE", "cpu")
        self.normalize = normalize

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = _load_model(self.model_name, self.device)
        vectors = model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_documents([query])[0]


class FAISSVectorStore:
    """In-memory and disk-persisted FAISS cosine-similarity index."""

    def __init__(self, embedder) -> None:
        self.embedder = embedder
        self.index: faiss.Index | None = None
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
            raise ValueError(f"Embedding dimension mismatch: index={self.index.d}, incoming={dim}")

        self.index.add(vectors)
        self.chunks.extend(chunks)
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
        return out_dir

    @classmethod
    def load(cls, directory: str | Path, embedder) -> FAISSVectorStore:
        """Load a previously saved FAISS index and chunk metadata."""
        in_dir = Path(directory)
        index_path = in_dir / "index.faiss"
        chunks_path = in_dir / "chunks.json"
        if not index_path.is_file() or not chunks_path.is_file():
            raise FileNotFoundError(f"Missing index.faiss or chunks.json in {in_dir}")

        store = cls(embedder=embedder)
        store.index = faiss.read_index(str(index_path))
        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        store.chunks = [DocumentChunk(**chunk) for chunk in raw_chunks]
        return store


class DocumentRetriever:
    """Coordinates document loading, chunking, FAISS indexing, and citation retrieval."""

    def __init__(
        self,
        embedder=None,
        *,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.store = FAISSVectorStore(embedder or SentenceTransformerEmbeddings())

    def ingest_files(self, file_paths: list) -> dict[str, Any]:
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
