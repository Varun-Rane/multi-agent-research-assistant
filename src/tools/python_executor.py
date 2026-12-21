"""Restricted tabular data analysis tools using Pandas and NumPy."""

from __future__ import annotations

import ast
from heapq import nlargest
from itertools import combinations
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


def profile_tabular_dataset(file_path: str | Path) -> dict[str, Any]:
    """Compute the statistics the assistant and data page use."""
    return profile_dataframe(load_tabular_dataset(file_path), Path(file_path))


def profile_dataframe(df: pd.DataFrame, path: Path) -> dict:
    """Keep summary statistics in graph checkpoints. The data page previews the live table."""

    numeric = df.select_dtypes(include=[np.number])

    numeric_summary: dict[str, dict[str, float | int | None]] = {}
    for col, values in numeric.items():
        series = values.dropna()
        if series.empty:
            numeric_summary[str(col)] = {"count": 0}
            continue
        numeric_summary[str(col)] = {
            "count": len(series),
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std(ddof=1)), 4) if len(series) > 1 else 0.0,
            "min": round(float(series.min()), 4),
            "median": round(float(series.median()), 4),
            "max": round(float(series.max()), 4),
        }

    top_correlations = []
    if len(numeric.columns) >= 2:
        corr = numeric.corr()
        top_correlations = nlargest(5, correlation_pairs(corr), key=lambda p: abs(p["pearson_r"]))

    return {
        "file_name": path.name,
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
        "missing_values": {str(col): int(cnt) for col, cnt in df.isna().sum().items()},
        "numeric_summary": numeric_summary,
        "top_correlations": top_correlations,
    }


def correlation_pairs(corr: pd.DataFrame):
    """Yield each column pair once so only the five strongest need to be kept."""
    for i, j in combinations(range(len(corr.columns)), 2):
        value = corr.iat[i, j]
        if pd.notna(value):
            yield {
                "col_a": str(corr.columns[i]),
                "col_b": str(corr.columns[j]),
                "pearson_r": round(float(value), 4),
            }


# Only expose operations with known in-memory semantics. In particular, never
# hand a snippet a live module, a callable, or an arbitrary attribute.
_METHODS = set(
    "abs count describe dropna head isna max mean median min mode notna nunique "
    "round std sum tail to_dict tolist value_counts var".split()
)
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


def _select_columns(table, selection: ast.expr):
    if not isinstance(table, pd.DataFrame):
        raise RestrictedExecutionError("Only tables support column selection.")
    multiple = isinstance(selection, ast.List)
    columns = selection.elts if multiple else [selection]
    names = []
    for column in columns:
        if not isinstance(column, ast.Constant) or not isinstance(column.value, str):
            raise RestrictedExecutionError("Use literal column names.")
        names.append(column.value)
    if len(names) != len(set(names)):
        raise RestrictedExecutionError("Select each column only once.")
    return table[names if multiple else names[0]]


def _call(node: ast.Call, df: pd.DataFrame):
    """Allow named functions and a small set of read-only Pandas methods."""
    func = node.func
    name = ""
    if isinstance(func, ast.Name):
        name = func.id
    elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        name = f"{func.value.id}.{func.attr}"
    if name in _FUNCTIONS and len(node.args) == 1:
        return _FUNCTIONS[name](_evaluate(node.args[0], df))

    if not isinstance(func, ast.Attribute) or func.attr not in _METHODS:
        raise RestrictedExecutionError("Unsupported function or method.")
    obj = _evaluate(func.value, df)
    # Resolve on the class so a column name cannot supply a callable.
    method = getattr(type(obj), func.attr, None)
    if not isinstance(obj, (pd.Series, pd.DataFrame)) or method is None:
        raise RestrictedExecutionError("Unsupported method for this value.")
    if not node.args:
        return method(obj)
    if func.attr in {"head", "tail", "round"} and len(node.args) == 1:
        arg = node.args[0]
        if isinstance(arg, ast.Constant) and type(arg.value) is int:
            return method(obj, arg.value)
    raise RestrictedExecutionError("Unsupported method arguments.")


def _evaluate(node: ast.expr, df: pd.DataFrame) -> Any:
    """Interpret only the supported expressions. Never execute arbitrary Python."""
    if isinstance(node, ast.Name) and node.id == "df":
        return df
    if isinstance(node, ast.Subscript):
        return _select_columns(_evaluate(node.value, df), node.slice)
    if isinstance(node, ast.Call) and not node.keywords:
        return _call(node, df)
    if isinstance(node, ast.Attribute) and node.attr in {"shape", "size", "columns", "dtypes"}:
        obj = _evaluate(node.value, df)
        if isinstance(obj, pd.DataFrame) or (
            isinstance(obj, pd.Series) and node.attr in {"shape", "size"}
        ):
            return getattr(obj, node.attr)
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
