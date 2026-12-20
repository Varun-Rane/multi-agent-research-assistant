"""Restricted tabular data analysis tools using Pandas and NumPy."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.tools.document_tools import ALLOWED_DATA_EXTENSIONS, validate_uploaded_file


class RestrictedExecutionError(ValueError):
    """Raised when analysis code violates the restricted AST security policy."""


def load_tabular_dataset(file_path: str | Path) -> pd.DataFrame:
    """Validate and load a CSV or Excel dataset into a Pandas DataFrame."""
    validated = validate_uploaded_file(file_path, allowed_extensions=ALLOWED_DATA_EXTENSIONS)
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


# Only expose operations with known in-memory semantics. In particular, never
# hand a snippet a live module, a callable, or an arbitrary attribute.
_METHODS = {
    "abs",
    "count",
    "describe",
    "dropna",
    "head",
    "isna",
    "max",
    "mean",
    "median",
    "min",
    "mode",
    "notna",
    "nunique",
    "round",
    "std",
    "sum",
    "tail",
    "to_dict",
    "tolist",
    "value_counts",
    "var",
}
_FUNCTIONS = {
    "abs": abs,
    "float": float,
    "int": int,
    "len": len,
    "round": round,
    "max": max,
    "min": min,
    "sum": sum,
    "np.mean": np.mean,
    "np.median": np.median,
    "np.std": np.std,
    "np.min": np.min,
    "np.max": np.max,
    "np.sum": np.sum,
    "np.var": np.var,
    "pd.isna": pd.isna,
    "pd.notna": pd.notna,
}


def _evaluate(node: ast.expr, df: pd.DataFrame) -> Any:
    """Interpret the supported expression grammar, rejecting everything else."""
    if isinstance(node, ast.Name) and node.id == "df":
        return df
    if isinstance(node, ast.Subscript):
        table = _evaluate(node.value, df)
        if isinstance(table, pd.DataFrame):
            columns = node.slice.elts if isinstance(node.slice, ast.List) else [node.slice]
            names = []
            for column in columns:
                if not isinstance(column, ast.Constant) or not isinstance(column.value, str):
                    raise RestrictedExecutionError("Use literal column names.")
                names.append(column.value)
            if len(names) != len(set(names)):
                raise RestrictedExecutionError("Select each column only once.")
            return table[names if isinstance(node.slice, ast.List) else names[0]]
    if isinstance(node, ast.Attribute) and node.attr in {"shape", "size", "columns", "dtypes"}:
        obj = _evaluate(node.value, df)
        if isinstance(obj, pd.DataFrame) or (
            isinstance(obj, pd.Series) and node.attr in {"shape", "size"}
        ):
            return getattr(obj, node.attr)
    if isinstance(node, ast.Call) and not node.keywords:
        func = node.func
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            name = f"{func.value.id}.{func.attr}"
        else:
            name = ""
        if name in _FUNCTIONS and len(node.args) == 1:
            return _FUNCTIONS[name](_evaluate(node.args[0], df))
        if isinstance(func, ast.Attribute) and func.attr in _METHODS:
            obj = _evaluate(func.value, df)
            if isinstance(obj, (pd.Series, pd.DataFrame)):
                # Resolve on the class so a column name cannot supply a callable.
                method = getattr(type(obj), func.attr, None)
                if method is None:
                    raise RestrictedExecutionError("Unsupported method for this value.")
                if not node.args:
                    return method(obj)
                if func.attr in {"head", "tail", "round"} and len(node.args) == 1:
                    arg = node.args[0]
                    if isinstance(arg, ast.Constant) and type(arg.value) is int:
                        return method(obj, arg.value)
    raise RestrictedExecutionError("Unsupported analysis expression or arguments.")


def run_restricted_pandas_analysis(df: pd.DataFrame, code: str) -> Any:
    """Evaluate one result assignment using a small in-memory Pandas expression grammar."""
    if len(code) > 2048:
        raise RestrictedExecutionError("Analysis expression is too long.")
    try:
        tree = ast.parse(code, mode="exec")
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise RestrictedExecutionError("Invalid analysis syntax.") from exc

    if sum(1 for _ in ast.walk(tree)) > 100:
        raise RestrictedExecutionError("Analysis expression is too complex.")
    match tree.body:
        case [ast.Assign(targets=[ast.Name(id="result")], value=expression)]:
            return _evaluate(expression, df.copy())
        case _:
            raise RestrictedExecutionError("Expected one assignment to result.")
