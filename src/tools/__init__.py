"""Research and data execution tools package."""

from src.tools.academic_search import (
    AcademicPaper,
    ArxivSearchProvider,
    CombinedAcademicSearch,
    SemanticScholarSearchProvider,
)
from src.tools.document_tools import (
    ALLOWED_DATA_EXTENSIONS,
    ALLOWED_DOCUMENT_EXTENSIONS,
    ALLOWED_UPLOAD_EXTENSIONS,
    DocumentValidationError,
    export_report_docx,
    export_report_markdown,
    export_report_pdf,
    validate_uploaded_file,
)
from src.tools.python_executor import (
    RestrictedExecutionError,
    load_tabular_dataset,
    profile_tabular_dataset,
    run_restricted_pandas_analysis,
)
from src.tools.web_search import (
    DuckDuckGoWebSearchProvider,
    WebSearchResult,
    score_source_credibility,
)

__all__ = [
    "ALLOWED_DATA_EXTENSIONS",
    "ALLOWED_DOCUMENT_EXTENSIONS",
    "ALLOWED_UPLOAD_EXTENSIONS",
    "AcademicPaper",
    "ArxivSearchProvider",
    "CombinedAcademicSearch",
    "DocumentValidationError",
    "DuckDuckGoWebSearchProvider",
    "RestrictedExecutionError",
    "SemanticScholarSearchProvider",
    "WebSearchResult",
    "export_report_docx",
    "export_report_markdown",
    "export_report_pdf",
    "load_tabular_dataset",
    "profile_tabular_dataset",
    "run_restricted_pandas_analysis",
    "score_source_credibility",
    "validate_uploaded_file",
]
