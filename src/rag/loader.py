"""Document loader for PDF, TXT, and Markdown files preserving page metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

from src.tools.document_tools import (
    ALLOWED_DOCUMENT_EXTENSIONS,
    DocumentValidationError,
    validate_uploaded_file,
)
from src.utils.logging_config import get_logger

logger = get_logger("rag.loader")


@dataclass(frozen=True)
class LoadedDocumentPage:
    """Single extracted page or text section with provenance metadata."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def load_document(file_path: str | Path) -> list[LoadedDocumentPage]:
    """Load a validated PDF, TXT, or Markdown file into page-level sections.

    Args:
        file_path: Path to an uploaded document.

    Returns:
        Non-empty extracted pages with ``file_name``, ``file_path``, ``page``,
        ``total_pages``, and ``file_type`` metadata.
    """
    validated = validate_uploaded_file(
        file_path, allowed_extensions=ALLOWED_DOCUMENT_EXTENSIONS
    )
    ext = validated.suffix.lower()

    if ext == ".pdf":
        return _load_pdf(validated)
    return _load_text_file(validated, ext.lstrip("."))


def _load_pdf(path: Path) -> list[LoadedDocumentPage]:
    pages: list[LoadedDocumentPage] = []
    try:
        with pymupdf.open(str(path)) as doc:
            total_pages = len(doc)
            for page_idx, page in enumerate(doc, start=1):
                raw_text = page.get_text("text") or ""
                cleaned = raw_text.strip()
                if not cleaned:
                    continue
                pages.append(
                    LoadedDocumentPage(
                        text=cleaned,
                        metadata={
                            "file_name": path.name,
                            "file_path": str(path),
                            "file_type": "pdf",
                            "page": page_idx,
                            "total_pages": total_pages,
                        },
                    )
                )
    except DocumentValidationError:
        raise
    except Exception as exc:
        raise DocumentValidationError(
            f"Failed to parse PDF '{path.name}': {exc}"
        ) from exc

    logger.info("Loaded %d non-empty page(s) from '%s'.", len(pages), path.name)
    return pages


def _load_text_file(path: Path, file_type: str) -> list[LoadedDocumentPage]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1")

    cleaned = text.strip()
    if not cleaned:
        return []

    return [
        LoadedDocumentPage(
            text=cleaned,
            metadata={
                "file_name": path.name,
                "file_path": str(path),
                "file_type": file_type,
                "page": 1,
                "total_pages": 1,
            },
        )
    ]
