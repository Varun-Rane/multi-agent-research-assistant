"""Document validation and Markdown/PDF/DOCX report export utilities."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

logger = logging.getLogger(__name__)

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
    """Validate an uploaded document or dataset before processing.

    Checks path existence, extension allowlist, non-empty size, maximum size cap,
    and basic PDF header signature for ``.pdf`` files.
    """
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


def _sanitize_latin1(text: str) -> str:
    """Normalize common Unicode punctuation for core PDF Helvetica rendering."""
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2026": "...",
        "\u00a0": " ",
    }
    for src_ch, dst_ch in replacements.items():
        text = text.replace(src_ch, dst_ch)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_report_markdown(markdown_text: str, output_path: str | Path) -> Path:
    """Write a research report to a UTF-8 Markdown file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown_text, encoding="utf-8")
    logger.info("Exported Markdown report to %s", out)
    return out


def export_report_docx(markdown_text: str, output_path: str | Path) -> Path:
    """Export Markdown report content to a styled Word ``.docx`` file."""
    from docx import Document

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = Document()
    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        if not line:
            continue
        if line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=3)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=2)
        elif line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=1)
        elif line.startswith(("- ", "* ")):
            doc.add_paragraph(line[2:].strip(), style="List Bullet")
        else:
            doc.add_paragraph(line)

    doc.save(str(out))
    logger.info("Exported DOCX report to %s", out)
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

    usable_width = pdf.w - pdf.l_margin - pdf.r_margin
    for raw_line in markdown_text.splitlines():
        line = _sanitize_latin1(raw_line.rstrip())
        if not line:
            pdf.ln(3)
            continue

        pdf.set_x(pdf.l_margin)
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 15)
            pdf.multi_cell(usable_width, 8, line[2:].strip())
            pdf.ln(2)
        elif line.startswith("## "):
            pdf.set_font("Helvetica", "B", 13)
            pdf.multi_cell(usable_width, 7, line[3:].strip())
            pdf.ln(1)
        elif line.startswith("### "):
            pdf.set_font("Helvetica", "B", 11)
            pdf.multi_cell(usable_width, 6, line[4:].strip())
        elif line.startswith(("- ", "* ")):
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(usable_width, 5.5, f"* {line[2:].strip()}")
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(usable_width, 5.5, line)

    pdf.output(str(out))
    logger.info("Exported PDF report to %s", out)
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
        "size_kb": round(validated.stat().st_size / 1024, 1),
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
