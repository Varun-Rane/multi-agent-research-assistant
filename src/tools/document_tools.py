"""Document validation and Markdown/PDF/DOCX report export utilities."""

from __future__ import annotations

import os
import re
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

ALLOWED_DOCUMENT_EXTENSIONS = frozenset({".pdf", ".txt", ".md"})
ALLOWED_DATA_EXTENSIONS = frozenset({".csv", ".xlsx", ".xls"})
ALLOWED_UPLOAD_EXTENSIONS = ALLOWED_DOCUMENT_EXTENSIONS | ALLOWED_DATA_EXTENSIONS


class DocumentValidationError(ValueError):
    """Raised when an uploaded file fails type, size, or integrity validation."""


def validate_uploaded_file(
    file_path: str | Path,
    *,
    allowed_extensions: frozenset[str] = ALLOWED_UPLOAD_EXTENSIONS,
    max_size_mb: float | None = None,
) -> Path:
    """Check upload type, size and PDF signature before reading the contents."""
    path = Path(file_path)
    if not path.is_file():
        raise DocumentValidationError(f"File does not exist: {path}")

    ext = path.suffix.lower()
    if ext not in allowed_extensions:
        raise DocumentValidationError(
            f"Unsupported file type {ext!r}. Allowed: {sorted(allowed_extensions)}"
        )

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise DocumentValidationError(f"Uploaded file is empty: {path.name}")

    limit_mb = (
        max_size_mb if max_size_mb is not None else float(os.getenv("MAX_UPLOAD_FILE_MB", "25"))
    )
    if size_bytes > limit_mb * 1024 * 1024:
        raise DocumentValidationError(
            f"File '{path.name}' ({size_bytes / (1024 * 1024):.2f} MB) exceeds "
            f"maximum allowed size of {limit_mb:.1f} MB."
        )

    if ext == ".pdf":
        with path.open("rb") as fh:
            header = fh.read(5)
        if header != b"%PDF-":
            raise DocumentValidationError(
                f"File '{path.name}' has a .pdf extension but lacks a valid %PDF- header."
            )

    return path


_PDF_PUNCTUATION = str.maketrans(
    {
        "—": "--",
        "–": "-",
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "•": "*",
        "…": "...",
        "\u00a0": " ",
    }
)


def _report_lines(markdown: str):
    """Read the same headings, bullets and paragraphs for Word and PDF."""
    for line in markdown.splitlines():
        line = line.rstrip()
        marker, _, content = line.partition(" ")
        if marker in {"#", "##", "###", "-", "*"} and content:
            yield marker, content.strip()
        else:
            yield "", line


def export_report_markdown(markdown_text: str, output_path: str | Path) -> Path:
    """Write a research report to a UTF-8 Markdown file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown_text, encoding="utf-8")
    return out


def export_report_docx(markdown_text: str, output_path: str | Path) -> Path:
    """Export Markdown report content to a styled Word ``.docx`` file."""
    from docx import Document

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = Document()
    for marker, text in _report_lines(markdown_text):
        if marker.startswith("#"):
            doc.add_heading(text, level=len(marker))
        elif marker in {"-", "*"}:
            doc.add_paragraph(text, style="List Bullet")
        elif text:
            doc.add_paragraph(text)

    doc.save(str(out))
    return out


def export_report_pdf(markdown_text: str, output_path: str | Path) -> Path:
    """Export Markdown report content to a readable PDF using ``fpdf2``."""
    from fpdf import FPDF

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_margins(15, 15, 15)

    # Each style gives the font size, line height and space after the line.
    headings = {"#": (15, 8, 2), "##": (13, 7, 1), "###": (11, 6, 0)}
    for marker, text in _report_lines(markdown_text):
        if not text:
            pdf.ln(3)
            continue
        if marker in {"-", "*"}:
            text = f"* {text}"
        text = text.translate(_PDF_PUNCTUATION).encode("latin-1", "replace").decode("latin-1")
        size, height, gap = headings.get(marker, (10, 5.5, 0))
        pdf.set_font("Helvetica", "B" if marker in headings else "", size)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, height, text)
        if gap:
            pdf.ln(gap)

    pdf.output(str(out))
    return out


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "uploaded_file"


def save_uploaded_bytes(
    filename: str,
    data: bytes,
    *,
    upload_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Persist uploaded file bytes safely and validate type, size, and signature."""
    target_dir = Path(upload_dir or os.getenv("UPLOAD_DIR", "data/uploads"))
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension {ext!r}. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}"
        )

    # Give each upload its own directory so two sessions can use the same filename.
    dest = Path(mkdtemp(dir=target_dir)) / safe_name
    try:
        dest.write_bytes(data)
        validated = validate_uploaded_file(dest)
    except Exception:
        dest.unlink(missing_ok=True)
        dest.parent.rmdir()
        raise

    return {
        "file_name": validated.name,
        "file_path": str(validated),
        "file_type": validated.suffix.lower().lstrip("."),
    }


EXPORTERS = {"md": export_report_markdown, "pdf": export_report_pdf, "docx": export_report_docx}


def export_report_files(
    text: str, *, base_name="research_report", export_dir=None, formats=("md", "pdf", "docx")
) -> dict[str, Path]:
    """Write only the requested formats, using a filename safe for local storage."""
    folder = Path(export_dir or os.getenv("EXPORT_DIR", "data/exports"))
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", base_name.lower()).strip("_")[:48] or "research_report"
    files = {}
    for extension in formats:
        extension = extension.lower().lstrip(".")
        if extension in EXPORTERS:
            files[extension] = EXPORTERS[extension](text, folder / f"{stem}.{extension}")
    return files
