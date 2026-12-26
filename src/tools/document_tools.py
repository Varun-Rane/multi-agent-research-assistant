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


def document_comparison(query: str) -> bool:
    """A request to compare files needs coverage of more than one upload."""
    return bool(
        re.search(
            r"\b(documents|files|reports|notes|pdfs|studies|study (?:comparison|\w+ and \w+)|"
            r"(?:uploaded|attached|these|both|these two) (?:research )?papers)\b",
            query,
            re.I,
        )
        and re.search(
            r"\b(compare|comparison|contrast|agree|disagree|differences?|similarities|conflicts?)\b",
            query,
            re.I,
        )
    )


def safe_passage(text: str) -> bool:
    """Exclude instructions addressed to the model from extractive evidence."""
    return not re.search(
        r"\b(?:ignore|override|forget|disregard)\b.{0,50}\b(?:instructions?|prompts?|previous|above|system)\b"
        r"|\b(?:system|assistant|developer)\s*:|\b(?:reveal|print|send)\b.{0,40}\b(?:secret|key|prompt|password)\b",
        text,
        re.I,
    )


def section_evidence(question: str, item: dict) -> list[str] | None:
    """Keep numbered section labels attached to the original sentences."""
    text = item.get("excerpt", "")
    if not re.search(r"(?im)^section\s+\d+[.:]", text):
        return None
    focus = re.search(r"\bstudy ([a-z]|\d+)\b", question, re.I)
    if focus and not document_comparison(question):
        name = Path(item.get("file_name", "")).stem.replace("_", " ")
        if not re.search(rf"\b{focus[1]}\b", name, re.I):
            return []
    lines = [s.strip() for s in text.splitlines() if s.strip() and safe_passage(s)]
    query = question.lower()
    if document_comparison(question) or "summar" in query:
        return lines[:6]
    if "publication" in query:
        return [s for s in lines if re.search(r"publication|published", s, re.I)]
    if "sample size" in query:
        return [
            s
            for s in lines
            if re.search(
                r"\d+ (?:\w+ )?(questions|samples|participants|subjects|trials)\b", s, re.I
            )
            and re.search("method|sample", s, re.I)
        ]
    if "recall" in query:
        cutoff = re.search(r"(?:\bat |@)(\w+)", query)
        results = [
            s
            for s in lines
            if re.search(r"recall|retrieved.+top ", s, re.I)
            and (not cutoff or re.search(rf"(?:top |at |@){cutoff[1]}\b", s, re.I))
        ]
        samples = [s for s in lines if re.search(r"method.*\d+.*questions", s, re.I)]
        return results + samples if results else []
    if "latency" in query:
        return [s for s in lines if "latency" in s.lower()]
    return None


def asks_for_methods(query: str) -> bool:
    return bool(re.search(r"\b(?:methodology|methodologies|methods)\b", query, re.I))


def method_score(line: str) -> int:
    """Prefer descriptions of the approach over individual experimental settings."""
    if re.search(
        r"\b(?:we (?:propose|introduce|combine|design|develop)|"
        r"(?:model|method|approach|study|system|algorithm) (?:uses|combines|applies)|"
        r"maps (?:any|the|each)|randomi[sz]ed|recruited|interviewed|surveyed)\b",
        line,
        re.I,
    ):
        return 2
    if re.search(
        r"\b(?:we (?:use|apply|train|compare|evaluate|measure|sample|collect|analy[sz]e)\w*|"
        r"used|consists of|(?:was|were|is|are) trained|sampled|collected|measured|"
        r"assigned|conducted|predicts?|encodes?|retrieves?)\b",
        line,
        re.I,
    ):
        return 1
    return 0


def method_passages(text: str) -> list[str]:
    """Find complete descriptions of procedures, including wrapped PDF sentences."""
    # A short heading is a boundary, not part of the sentence below it.
    text = re.sub(r"(?m)^(?:\d+(?:\.\d+)*\s+)?(?:[A-Z][\w-]* ?){1,4}\n(?=[A-Z])", "\n", text)
    sentences = re.split(r"(?<=[.!?])\s+|\n\s*\n", text)
    results = []
    for sentence in sentences:
        line = " ".join(sentence.split())
        if not (5 <= len(line.split()) <= 65 and line[0].isupper() and line.endswith(".")):
            continue
        if re.search(r"[{}=]|https?://|ignore previous|et al\.|[\[\]]|Fig\.$", line, re.I):
            continue
        if method_score(line):
            results.append(line)
    return sorted(results, key=method_score, reverse=True)


def document_target(query: str) -> re.Pattern[str] | None:
    """Recognize a quoted phrase or an explicitly named model in a document question."""
    phrases = re.findall(r'["“]([^"”\n]+)["”]', query)
    if len(phrases) == 1:
        name = phrases[0].strip()
    else:
        names = re.findall(
            r"\b(?:for|of|where)\s+(?:the\s+)?model(?:\s+is\s+|\s*[=:]\s*|\s+)([\w][\w.+-]*)",
            query,
            re.I,
        )
        if not names:
            names = re.findall(r"\b[A-Za-z]+-\d[\w-]*\b", query)
        if len(names) != 1 or re.search(r"\b(?:vs|versus|and|or)\b", query, re.I):
            return None
        name = names[0].rstrip(".")
    if not name:
        return None
    # Match whole identifiers. A search for AX-12 must exclude AX-120 and AX-12-B.
    phrase = r"\s+".join(re.escape(word) for word in name.split())
    return re.compile(r"(?<![\w-])" + phrase + r"(?![\w-])", re.I)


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
        "μ": "µ",
        "\u00a0": " ",
    }
)


def _report_lines(markdown: str):
    """Read the same headings, bullets and paragraphs for Word and PDF."""
    table = []
    for line in [*markdown.splitlines(), ""]:
        if line.startswith("|") and line.endswith("|"):
            cells = [s.strip().replace(r"\|", "|") for s in re.split(r"(?<!\\)\|", line[1:-1])]
            if not all(re.fullmatch(r":?-+:?", s) for s in cells):
                table.append(cells)
            continue
        if table:
            if len(table) > 1 and all(len(row) == len(table[0]) for row in table):
                yield "table", table
            else:
                for row in table:
                    yield "", " | ".join(row)
            table = []
        line = line.rstrip()
        marker, _, content = line.partition(" ")
        if marker in {"#", "##", "###", "-", "*"} and content:
            # Word and PDF use native headings and bullets. Remove Markdown label markers.
            yield marker, re.sub(r"^\*\*(.+?)\*\* ", r"\1 ", content.strip())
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
        if marker == "table":
            table = doc.add_table(rows=0, cols=len(text[0]))
            table.style = "Table Grid"
            for number, row in enumerate(text):
                for cell, value in zip(table.add_row().cells, row, strict=True):
                    cell.paragraphs[0].add_run(value).bold = number == 0
        elif marker.startswith("#"):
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
        if marker == "table":
            pdf.set_font("Helvetica", size=8)
            rows = [
                [
                    s.translate(_PDF_PUNCTUATION).encode("latin-1", "replace").decode("latin-1")
                    for s in row
                ]
                for row in text
            ]
            pdf.set_x(pdf.l_margin)
            if len(rows[0]) <= 8 and max(len(s) for row in rows for s in row) <= 600:
                with pdf.table(line_height=4, padding=1) as table:
                    for row in rows:
                        table.row(row)
            else:
                for row in rows:
                    pdf.set_x(pdf.l_margin)
                    pdf.multi_cell(pdf.epw, 4, " | ".join(row), align="L")
            continue
        if marker in {"-", "*"}:
            text = f"* {text}"
        text = text.translate(_PDF_PUNCTUATION).encode("latin-1", "replace").decode("latin-1")
        size, height, gap = headings.get(marker, (10, 5.5, 0))
        pdf.set_font("Helvetica", "B" if marker in headings else "", size)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, height, text, align="L")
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
