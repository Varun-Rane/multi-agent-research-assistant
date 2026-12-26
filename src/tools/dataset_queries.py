"""Answer simple questions about a table using exact matches on the current upload."""

import re
from pathlib import Path

import pandas as pd

from src.tools.python_executor import load_tabular_dataset, profile_dataframe

MAX_GROUPS = 20
STATISTIC = re.compile(
    r"\b(sum|total|mean|average|median|minimum|maximum|min|max|std|standard deviation|count)\b",
    re.I,
)


class DatasetQuestionError(ValueError):
    """The requested rows cannot be identified safely."""


def dataset_label(profile: dict) -> str:
    name = profile.get("file_name", "Dataset")
    if profile.get("scope"):
        return f"{name} ({profile['scope']})"
    return name


def _split_question(question: str) -> tuple[str, str, str]:
    """Separate the measurement from a trailing filter or grouping instruction."""
    text = " ".join(question.split()).strip(" ?!.,")
    # A publication search can name a model without asking for a row filter.
    text = re.split(
        r"\s+with\s+(?:the\s+)?(?:published|academic|literature)\b", text, maxsplit=1, flags=re.I
    )[0]
    dimension = re.search(r"\b(monthly|regional|yearly)\b", text, re.I)
    if dimension and not re.search(r"\bby\b", text, re.I):
        column = {"monthly": "month", "regional": "region", "yearly": "year"}[dimension[1].lower()]
        if not STATISTIC.search(text) and "recorded" in text.lower():
            text = "total " + text
        return text, "group", column
    leading = re.fullmatch(r"for (.+?), (.+)", text, re.I)
    if leading:
        return leading[2], "filter", leading[1]
    parts = re.split(
        r"\s+(for each|grouped by|by|per|for|where|of(?= model ))\s+", text, maxsplit=1, flags=re.I
    )
    if len(parts) == 1:
        return text, "", ""
    measure, keyword, selector = parts
    if keyword.lower() == "for" and re.fullmatch(
        r"(?:(?:my|this|the|uploaded|all) )*(?:dataset|file|rows|data)", selector, re.I
    ):
        return measure, "", ""
    selector = re.sub(
        r" in (?:my |the |this |uploaded |benchmark )*(?:dataset|file|data)$",
        "",
        selector,
        flags=re.I,
    )
    kind = "filter" if keyword.lower() in {"for", "where", "of"} else "group"
    return measure, kind, selector


def dataset_request(question: str, history: list[dict]) -> tuple[str, str, str]:
    """Carry the user's previous measurement or scope into a short follow-up."""
    questions = [m["content"] for m in history if m.get("role") == "user"]
    measure, kind, selector = "", "", ""
    for text in [*questions, question]:
        current, mode, value = _split_question(text)
        followup = re.fullmatch(r"(what about|how about|what is|and) (?:the )?(.+)", current, re.I)
        if measure and followup and STATISTIC.search(measure):
            subject = followup[2]
            if STATISTIC.fullmatch(subject):
                measure = STATISTIC.sub(subject, measure)
                if mode:
                    kind, selector = mode, value
                continue
            if kind and not mode and "about" in followup[1].lower():
                if subject.casefold() in {"overall", "all rows"}:
                    kind, selector = "", ""
                else:
                    kind, selector = "filter", subject
                continue
        measure, kind, selector = current, mode, value
    # Ordinary research questions also use "by" and "for". Only filter a table
    # when a statistic or a table operation is actually requested.
    if not STATISTIC.search(measure) and not re.search(
        r"\b(rows|columns|missing|correlation)\b", measure, re.I
    ):
        return measure, "", ""
    return measure, kind, selector


def local_statistic(question: str, history: list[dict]) -> bool:
    """Only take the local shortcut for a scoped statistic with no other requested sources."""
    measure, kind, _ = dataset_request(question, history)
    external = re.search(
        r"\b(papers?|studies|published|web|online|literature|research|documents?|pdf|sources?)\b",
        question,
        re.I,
    )
    return bool(kind and STATISTIC.search(measure) and not external)


def _column(df: pd.DataFrame, name: str):
    matches = [c for c in df if str(c).strip().casefold() == name.casefold()]
    if len(matches) != 1:
        raise DatasetQuestionError("Specify one existing column to group or filter the rows.")
    return matches[0]


def _filter_rows(df: pd.DataFrame, selector: str):
    """Match one column and value, or infer the column only when it is unique."""
    value = selector.strip()
    columns = list(df)
    # Longest first so 'model name' takes precedence over 'model'.
    for col in sorted(df.columns, key=lambda c: len(str(c)), reverse=True):
        prefix = re.match(
            re.escape(str(col).strip()) + r"(?:\s*(?:==?|:)\s*|\s+is\s+|\s+)", value, re.I
        )
        if prefix:
            columns = [_column(df, str(col).strip())]
            value = value[prefix.end() :]
            break

    value = value.strip().strip("\"'")
    match = None
    for col in columns:
        labels = df[col].astype("string").str.strip()
        mask = labels.str.casefold().eq(value.casefold()).fillna(False)
        if not mask.any():
            continue
        if match is not None:
            raise DatasetQuestionError(
                "This value matches multiple columns. Use 'where column = value'."
            )
        match = (f"{col} = {labels[mask].iloc[0]}", df.loc[mask])
    if match is None or not value:
        raise DatasetQuestionError(
            "No rows match this filter. Check the value or use 'where column = value'."
        )
    return match


def dataset_operations(question):
    """Keep independent aggregations separate. Leave row filters to the scoped parser."""
    text = question.lower()
    if re.search(r"\bwhere\b|^for\b|\bfor (?!each\b|this\b|the dataset\b)", text):
        return []
    groups = []
    for match in re.finditer(
        r"\b(monthly|regional|yearly)\b|\b(?:by|per|across|for each) (?:the )?(\w+)", text
    ):
        name = {"monthly": "month", "regional": "region", "yearly": "year"}.get(match[1]) or match[
            2
        ].removesuffix("s")
        groups.append(name)
    operations = []
    stats = {
        "average": "mean",
        "sum": "total",
        "maximum": "max",
        "minimum": "min",
        "standard deviation": "std",
    }
    for match in STATISTIC.finditer(text):
        operations.append(stats.get(match[0], match[0]))
    if re.search(r"\bdescriptive statistics\b", text):
        operations.extend(["mean", "median", "min", "max", "std"])
    operations.extend("by " + name for name in groups)
    if re.search(r"\btrends?\b", text):
        operations.append("trend")
    if re.search(r"\b(?:missing|nulls?|blanks?)\b", text):
        operations.append("missing values")
    if re.search(r"\b(?:visuali[sz]\w*|charts?|graphs?|plots?)\b", text):
        operations.append("visualization")
    operations = list(dict.fromkeys(operations))
    if len(operations) < 2 or (
        len(operations) == 2 and len(groups) == 1 and STATISTIC.search(text)
    ):
        return []
    return operations if groups or STATISTIC.search(text) or "visualization" in operations else []


def analyze_operations(path, question, operations):
    """Compute all requested summaries in one read, retaining only bounded chart series."""
    df = load_tabular_dataset(path)
    profile = profile_dataframe(df, path)
    summary = profile["numeric_summary"]
    columns = [c for c in summary if re.search(rf"\b{re.escape(c)}\b", question, re.I)]
    if not columns and len(summary) == 1:
        columns = list(summary)
    if len(columns) != 1:
        raise DatasetQuestionError("Specify one numeric column for the requested analysis.")
    metric = columns[0]
    stats = summary[metric]
    facts = {}
    charts = {}
    issues = {}
    profile.update(operations=facts, charts=charts, operation_issues=issues)
    missing = profile["missing_values"]
    if "missing values" in operations:
        details = []
        for col, n in missing.items():
            if n:
                examples = profile["missing_rows"].get(col, [])
                location = " (" + " / ".join(examples) + ")" if examples else ""
                details.append(f"{col} has {n} missing value{'s' if n != 1 else ''}{location}.")
        facts["missing values"] = " ".join(details) or "No missing values were found."
    for op in dict.fromkeys([*operations, "mean"]):
        if op in stats:
            facts[op] = f"{op.capitalize()} recorded {metric} is {stats[op]:g}."
    groups = [op[3:] for op in operations if op.startswith("by ")]
    if "trend" in operations and not groups:
        groups = [str(c).lower() for c in df if str(c).lower() in {"month", "date", "year"}][:1]
    statistic = next((op for op in operations if op in stats), "total")
    for name in groups:
        key = "by " + name
        try:
            col = _column(df, name)
        except DatasetQuestionError:
            issues[key] = f"No unique {name} column."
            continue
        grouped = df.groupby(col, sort=False, observed=True, dropna=False)[metric]
        if grouped.ngroups > MAX_GROUPS:
            issues[key] = f"More than {MAX_GROUPS} groups. Narrow the selection."
            continue
        values = grouped.sum(min_count=1) if statistic == "total" else grouped.agg(statistic)
        ordered = False
        if name in {"month", "date", "year"}:
            labels = values.index.astype(str)
            dates = (
                pd.to_datetime(labels.str[:3], format="%b", errors="coerce")
                if name == "month"
                else pd.to_datetime(labels, errors="coerce")
            )
            if dates.notna().all() and dates.is_unique:
                values = values.iloc[dates.argsort()]
                ordered = True
            elif pd.api.types.is_numeric_dtype(values.index) and not values.index.hasnans:
                values = values.sort_index()
                ordered = True
        if values.isna().all():
            issues[key] = "No recorded values for this aggregation."
            continue
        rows = [
            {"group": str(label), "value": None if pd.isna(v) else round(float(v), 4)}
            for label, v in values.items()
        ]
        label = f"{statistic.capitalize()} recorded {metric} by {name}"
        parts = [
            f"{r['group']} {r['value']:g}"
            if r["value"] is not None
            else f"{r['group']} unavailable"
            for r in rows
        ]
        facts[key] = label + " — " + ", ".join(parts) + "."
        if values.count() > 1 and values.max() != values.min():
            highest = ", ".join(map(str, values.index[values == values.max()]))
            lowest = ", ".join(map(str, values.index[values == values.min()]))
            facts[key] += f" Highest in {highest}, lowest in {lowest}."
        if "trend" in operations and ordered and len(values) > 1 and values.notna().all():
            changes = values.diff().dropna()
            direction = (
                "rose"
                if (changes > 0).all()
                else "fell"
                if (changes < 0).all()
                else "held steady"
                if (changes == 0).all()
                else "rose then fell"
                if len(changes) == 2 and changes.iloc[0] > 0 > changes.iloc[1]
                else "varied"
            )
            facts["trend"] = (
                f"Recorded {metric} {direction} from {values.index[0]} to {values.index[-1]}."
            )
        if "visualization" in operations:
            charts[key] = {"title": label, "rows": rows}
    if missing.get(metric):
        for key in ("total", "trend"):
            if key in facts:
                facts[key] += (
                    f" Based on {stats['count']} recorded values ({missing[metric]} missing)."
                )
                if key == "trend":
                    facts[key] += (
                        " Incomplete periods may understate the total."
                        if statistic == "total"
                        else " Incomplete periods may affect this trend."
                    )
    return profile


def dataset_profiles(path: Path, kind: str, selector: str) -> list[dict]:
    """Filter before computing statistics. Only summaries leave this function."""
    df = load_tabular_dataset(path)
    if not kind:
        return [profile_dataframe(df, path)]
    if kind == "filter":
        groups = [_filter_rows(df, selector)]
    else:
        column = _column(df, selector)
        grouped = df.groupby(column, sort=False, dropna=False, observed=True)
        if grouped.ngroups > MAX_GROUPS:
            raise DatasetQuestionError(
                f"More than {MAX_GROUPS} groups. Filter to one value instead."
            )
        groups = (
            (f"{column} = {value if pd.notna(value) else '(missing)'}", rows)
            for value, rows in grouped
        )

    profiles = []
    for label, rows in groups:
        profile = profile_dataframe(rows, path)
        profile.update(scope=label, total_rows=len(df))
        profiles.append(profile)
    return profiles
