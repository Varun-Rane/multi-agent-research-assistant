"""Restricted tabular data analysis tools using Pandas and NumPy."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.tools.document_tools import ALLOWED_DATA_EXTENSIONS, validate_uploaded_file

_FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "exit",
        "quit",
    }
)


class RestrictedExecutionError(ValueError):
    """Raised when analysis code violates the restricted AST security policy."""


def load_tabular_dataset(file_path: str | Path) -> pd.DataFrame:
    """Validate and load a CSV or Excel dataset into a Pandas DataFrame."""
    validated = validate_uploaded_file(
        file_path, allowed_extensions=ALLOWED_DATA_EXTENSIONS
    )
    ext = validated.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(validated)
    return pd.read_excel(validated)


def profile_tabular_dataset(
    file_path: str | Path,
    *,
    max_categorical_cols: int = 8,
    max_preview_rows: int = 5,
) -> dict[str, Any]:
    """Compute deterministic descriptive statistics and trends for a dataset."""
    df = load_tabular_dataset(file_path)
    path = Path(file_path)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    numeric_summary: dict[str, dict[str, float | int | None]] = {}
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            numeric_summary[str(col)] = {"count": 0}
            continue
        numeric_summary[str(col)] = {
            "count": int(series.count()),
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std(ddof=1)), 4) if len(series) > 1 else 0.0,
            "min": round(float(series.min()), 4),
            "median": round(float(series.median()), 4),
            "max": round(float(series.max()), 4),
        }

    categorical_summary: dict[str, dict[str, int]] = {}
    for col in categorical_cols[:max_categorical_cols]:
        counts = df[col].dropna().astype(str).value_counts().head(5)
        categorical_summary[str(col)] = {str(k): int(v) for k, v in counts.items()}

    top_correlations: list[dict[str, Any]] = []
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True)
        for i, c1 in enumerate(numeric_cols):
            for c2 in numeric_cols[i + 1 :]:
                val = corr.loc[c1, c2]
                if pd.notna(val):
                    top_correlations.append(
                        {"col_a": str(c1), "col_b": str(c2), "pearson_r": round(float(val), 4)}
                    )
        top_correlations.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)

    return {
        "file_name": path.name,
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
        "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {str(col): int(cnt) for col, cnt in df.isna().sum().items()},
        "numeric_summary": numeric_summary,
        "categorical_top_values": categorical_summary,
        "top_correlations": top_correlations[:5],
        "preview_rows": df.head(max_preview_rows).fillna("").to_dict(orient="records"),
    }


def _validate_ast(tree: ast.AST) -> None:
    """Reject imports, dunder attribute access, and unsafe builtins."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise RestrictedExecutionError("Import and scope statements are forbidden.")
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise RestrictedExecutionError(f"Use of forbidden identifier '{node.id}'.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise RestrictedExecutionError(
                f"Dunder attribute access '{node.attr}' is forbidden."
            )


def run_restricted_pandas_analysis(df: pd.DataFrame, code: str) -> Any:
    """Execute AST-validated Pandas/NumPy expressions on a DataFrame copy.

    The snippet must assign its output to ``result``. No OS, filesystem,
    network, or import capabilities are exposed.
    """
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise RestrictedExecutionError(f"Invalid analysis syntax: {exc}") from exc

    _validate_ast(tree)

    safe_builtins: dict[str, Any] = {
        "len": len,
        "min": min,
        "max": max,
        "sum": sum,
        "round": round,
        "sorted": sorted,
        "abs": abs,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "range": range,
        "enumerate": enumerate,
        "zip": zip,
    }
    namespace: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "df": df.copy(),
        "pd": pd,
        "np": np,
        "result": None,
    }
    compiled = compile(tree, filename="<restricted_pandas>", mode="exec")
    exec(compiled, namespace, namespace)  # noqa: S102
    return namespace.get("result")
