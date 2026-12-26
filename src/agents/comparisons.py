"""Compare simple statements using the cited text and explicit units."""

import re
from dataclasses import dataclass
from decimal import Decimal

from src.state import ResearchState

# Units outside this table must match exactly, including case (MW and mW differ).
_SECONDS = {
    "ns": Decimal("1e-9"),
    "us": Decimal("1e-6"),
    "µs": Decimal("1e-6"),
    "μs": Decimal("1e-6"),
    "ms": Decimal("1e-3"),
    "s": Decimal(1),
    "min": Decimal(60),
}
_COLUMN_UNITS = set(_SECONDS) | {"%", "W", "kW", "MW", "mW", "Wh", "kWh", "MWh"}
_VALUE = r"([+-]?\d+(?:\.\d+)?)"
_STATEMENT = re.compile(
    rf"(.+?)(?: (?:is|was|were|reached) |:\s*|\s*=\s*){_VALUE}\s*([a-zA-Zµμ%]*)"
)


def measurement(text: str, dataset: bool):
    """Recognize one value. Keep the subject, statistic and experimental context together."""
    if dataset:
        # A computed fact may carry its unit in the column, e.g. latency_ms.
        match = re.fullmatch(rf"The (\w+) of (.+?) in .+ is {_VALUE}", text)
        if not match:
            return None
        statistic, column, value = match.groups()
        unit = ""
        suffix = re.fullmatch(r"(.+?)(?:_([a-zA-Zµμ%]+)| \(([^)]+)\)| \[([^\]]+)\])", column)
        if suffix:
            candidate = suffix[2] or suffix[3] or suffix[4]
            if candidate in _COLUMN_UNITS:
                column, unit = suffix[1], candidate
        name = f"{statistic} {column}"
    else:
        match = _STATEMENT.fullmatch(text)
        if not match:
            return None
        name, value, unit = match.groups()
    name = re.sub(r"^the ", "", name, flags=re.I)
    name = re.sub(r"^average ", "mean ", name, flags=re.I)
    return name.casefold(), Decimal(value), unit


@dataclass
class Reading:
    source_id: str
    origin: str
    text: str
    dataset: bool
    value: Decimal
    unit: str


def retrieval_result(lines):
    """Check that the reported top-k percentage agrees with its sample size."""
    text = " ".join(lines)
    sample = re.findall(r"tested on (?:the same )?(\d+) (?:synthetic )?questions", text, re.I)
    hits = re.findall(
        r"(\d+) questions retrieved the correct passage in the top (\w+) "
        r"\((\d+(?:\.\d+)?)%\)",
        text,
        re.I,
    )
    if len(sample) != 1 or len(hits) != 1 or not int(sample[0]):
        return None
    count, cutoff, percent = hits[0]
    if int(count) <= int(sample[0]) and 100 * int(count) == Decimal(percent) * int(sample[0]):
        return int(count), int(sample[0]), cutoff, Decimal(percent)
    return None


def retrieval_difference(verified, sources):
    by_id = {}
    for finding in verified:
        for sid in finding["source_ids"]:
            if sources.get(sid, {}).get("type") == "document":
                by_id.setdefault(sid, []).append(finding["claim"])
    if len(by_id) != 2:
        return ""
    a, b = sorted(by_id, key=lambda sid: sources[sid].get("title", ""))
    left, right = retrieval_result(by_id[a]), retrieval_result(by_id[b])
    if not left or not right or left[1:3] != right[1:3]:
        return ""
    if not any("the same" in line.lower() for lines in by_id.values() for line in lines):
        return ""
    diff = right[3] - left[3]
    return (
        f"Top-{left[2]} retrieval was {left[0]}/{left[1]} ({left[3]}%) [{a}] "
        f"and {right[0]}/{right[1]} ({right[3]}%) [{b}]. "
        f"The difference is {abs(diff)} percentage points [{a}] [{b}]."
    )


def compare_findings(verified: list[dict], state: ResearchState) -> tuple[list, list, str]:
    """Only compare independent sources. Derive every description from verified text."""
    sources = {s["source_id"]: s for s in state.get("sources", []) if s.get("source_id")}
    scoped = {d["source_id"] for d in state.get("data_analysis_results", []) if d.get("scope")}
    readings: dict[str, dict[str, Reading]] = {}
    statements = {}
    conflicts = []
    notes = []
    gap = ""
    for claim in verified:
        sid = claim["source_ids"][0]
        source = sources.get(sid, {})
        origin = source.get("file_path") or source.get("url") or sid
        dataset = source.get("type") == "dataset"
        if sid in scoped:
            # Different groups are expected to have different means.
            continue
        text = " ".join(claim["claim"].split()).removesuffix(".")

        # Only recognize a literal negation when the rest of the statement is identical.
        positive = re.sub(r"\b(is|are|was|were|can) not (?!only )", r"\1 ", text, count=1)
        negative = positive != text
        opposite = statements.get((positive, not negative))
        if opposite and opposite[1] != origin:
            other, _, original = opposite
            conflicts.append(
                {
                    "topic": "Opposite statements",
                    "description": f"{original} [{other}] vs {text} [{sid}].",
                    "conflicting_source_ids": [other, sid],
                }
            )
        statements.setdefault((positive, negative), (sid, origin, text))

        result = measurement(text, dataset)
        if not result:
            continue
        name, value, unit = result
        family = "time" if unit in _SECONDS else unit
        # Keep one reference per unit family so a missing unit cannot mask a later conflict.
        group = readings.setdefault(name, {})
        previous = group.get(family) or next(iter(group.values()), None)
        current = Reading(sid, origin, text, dataset, value, unit)
        if family not in group or group[family].dataset:
            group[family] = current
        if not previous or previous.origin == origin or (dataset and previous.dataset):
            continue

        pair = f"{previous.text} [{previous.source_id}] vs {text} [{sid}]."
        if unit in _SECONDS and previous.unit in _SECONDS:
            equal = value * _SECONDS[unit] == previous.value * _SECONDS[previous.unit]
        elif unit != previous.unit or (not unit and "latency" in name):
            reason = "different units" if unit and previous.unit else "a missing unit"
            gap = f"Cannot compare {name} because of {reason}."
            notes.append(f"{gap} {pair}")
            continue
        else:
            equal = value == previous.value

        if equal:
            notes.append(f"Both sources report the same value.\n{pair}")
        elif dataset or previous.dataset:
            notes.append(f"Values differ. Check the evaluation conditions before comparing. {pair}")
        else:
            conflicts.append(
                {
                    "topic": "Conflicting measurements",
                    "description": pair,
                    "conflicting_source_ids": [previous.source_id, sid],
                }
            )
    if not (conflicts or notes) and len(readings) == 2:
        names = sorted(readings)
        mean = next(iter(readings[names[0]].values()))
        median = next(iter(readings[names[1]].values()))
        if (
            names[0].startswith("mean ")
            and names[1] == "median " + names[0].removeprefix("mean ")
            and mean.origin != median.origin
        ):
            gap = "No direct match. Mean and median are different statistics."
            notes.append(
                f"{gap} {mean.text} [{mean.source_id}] vs {median.text} [{median.source_id}]."
            )
    if not conflicts and (difference := retrieval_difference(verified, sources)):
        notes.append(difference)
    return conflicts, notes, gap
