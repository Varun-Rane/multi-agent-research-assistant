"""Identify requested study dimensions and find complete sentences on a single page."""

import re
import unicodedata

from src.tools.document_tools import document_comparison, safe_passage

# Request vocabulary, then the language authors commonly use in the paper.
CRITERIA = {
    "objectives": (
        r"(?:research )?(?:objectives?|goals?|aims?|purpose)",
        (
            r"we (?:present|propose|introduce|investigate|study|focus on|aim|"
            r"address|explore)|our goal|aims? to|purpose of"
        ),
    ),
    "architecture": (
        r"architectures?|components?|model design",
        (
            r"we combine .*with|architectur\w*|encoders?|components?|consists? of|"
            r"composed of|combin\w+ .*with"
        ),
    ),
    "retrieval": (
        r"retriev\w+|search mechanism",
        r"retriev\w+|passage selection|nearest neighbou?rs?|document search|inner product search",
    ),
    "generation": (
        r"generation|decoding",
        (
            r"generat\w+|decod\w+|predict\w* (?:each |the )?(?:target |"
            r"next )?token|marginali[sz]e over .*predictions"
        ),
    ),
    "training": (
        r"training|fine.tuning|optimization",
        r"(?:pre-?)?train\w*|fine.?tun\w+|gradient\w*|optimi[sz]\w+|negative examples",
    ),
    "evaluation": (
        r"evaluat\w+|metrics?|benchmarks?",
        r"evaluat\w+|test sets?|accuracy|benchmarks?|measure\w*|metrics?|we compare",
    ),
    "datasets": (r"datasets?|data sources?", r"datasets?|data sets?|corpus|corpora"),
    "findings": (
        r"findings|results",
        r"results show|outperform\w*|we (?:find|show|achieve)|improv\w+ over",
    ),
    "limitations": (
        r"limitations?|weaknesses|drawbacks?|challenges?",
        (
            r"limitations?|limited (?:to|by)|cannot|unable|fails?|failure\w*|"
            r"suffers?|drawbacks?|costly|challenging|difficult|poorly|"
            r"restricted to|requires? .*to be|needs? to be"
        ),
    ),
    "methods": (
        r"methodolog\w+|methods?",
        r"we (?:use|apply|train|propose|introduce)|our (?:method|approach|model)",
    ),
}


def paper_requirements(question):
    criteria = [
        name
        for name, (pattern, _) in CRITERIA.items()
        if re.search(rf"\b(?:{pattern})\b", question, re.I)
    ]
    variants = re.search(
        r"\b(?:differences? between|compare|contrast)\s+([\w-]+)\s+(?:and|vs\.?|versus)\s+([\w-]+)",
        question,
        re.I,
    )
    if variants and not document_comparison(question):
        criteria.extend(f"variant {name}" for name in variants.groups())
    if len(criteria) < 2:
        return [], []
    if "methods" in criteria and len(criteria) > 2:
        criteria.remove("methods")
    deliverables = []
    if document_comparison(question):
        for name, pattern in [
            ("similarities", r"similarit\w+|commonalities"),
            ("differences", r"differences?|contrast"),
            ("comparison table", r"tables?|tabular"),
        ]:
            if re.search(rf"\b(?:{pattern})\b", question, re.I):
                deliverables.append(name)
    if re.search(r"\b(?:page\w*|citations?|cite)\b", question, re.I):
        deliverables.append("page citations")
    return criteria, deliverables


# Prefer concrete descriptions of the authors' own procedure over topic mentions.
DETAIL = {
    "objectives": r"we (?:focus on|present|introduce|address|aim|propose)|our (?:goal|work aims)",
    "architecture": r"we (?:combine|build|use)|dual.encoder|consists? of|components? .*with",
    "retrieval": (
        r"retrieves? \w+ passages?|uses a dense encoder|inner product search|"
        r"closest|nearest|top.k documents|query vector"
    ),
    "generation": (
        r"generator .*produces?|predict .*token|marginali[sz]\w+ .*predictions|"
        r"generat\w+ .*sequence|autoregressive"
    ),
    "training": (
        r"we (?:train|fine.tune|optimi[sz]e)|fine.tuning .*encoder|"
        r"train .*end.to.end|optimi[sz]ed for|loss function|gradient descent"
    ),
    "evaluation": r"we (?:evaluate|measure|report|use)|metric|test set",
    "limitations": (
        r"costly|requires? .*to be|needs? to be|cannot solve|limited by|"
        r"drawback|fails to"
    ),
}


def detail_score(line, criterion):
    pattern = DETAIL.get(criterion, r"uses?|predict\w*|generates?|unlike|different|same|instead")
    if criterion.startswith("variant "):
        return (
            5
            if re.search(r"\b(?:same|different|instead|unlike|whereas|uses? the)\b", line, re.I)
            else 0
        )
    return (
        3 * bool(re.search(pattern, line, re.I))
        + bool(re.search(r"\b(?:we|our)\b", line, re.I))
        - bool(re.search(r"^(?:their|figure|appendi\w*|table|previous)\b|et al\.", line, re.I))
    )


def paper_passages(text, criterion):
    """Select on the criterion alone. Never join across pages or infer missing text."""
    pattern = (
        re.escape(criterion.removeprefix("variant "))
        if criterion.startswith("variant ")
        else CRITERIA[criterion][1]
    )
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=[a-z])-\s*\n(?=[a-z])", "", text)
    text = re.sub(r"(?m)^\d+(?:\.\d+)*\s*\n(?:[A-Z][^\n.]{0,38}\n){1,2}(?=[A-Z])", "\n\n", text)
    text = re.sub(r"(?<=\.)\d+\s+(?=[A-Z])", " ", text)
    lines = re.split(r"(?<=[.!?])\s+|\n\s*\n", text)
    matches = []
    for raw in lines:
        line = " ".join(raw.split())
        if not (35 <= len(line) <= 440 and line[0].isupper() and line.endswith(".")):
            continue
        if line.count("(") != line.count(")") or re.search(
            r"\b(?:Fig|Eq|Sec|Dr|Prof|e\.g|i\.e)\.$|\b\d+[A-Z][a-z]", line
        ):
            continue
        if not re.search(
            (
                r"\b(?:we|our|is|are|was|were|has|have|can|cannot|must|will|requires?|"
                r"uses?|maps?|applies|retrieves?|predicts?|generates?|relies|consists?|"
                r"employs?|includes?|combines?|trains?|evaluates?|aims?|allows?|shows?|"
                r"fails?|needs?|provides?|reports?|performs?|suffers?)\b"
            ),
            line,
            re.I,
        ):
            continue
        if not safe_passage(line) or re.search(
            r"https?://|[?=∑∈]|et al\.$|\.g\.$|^Their |\bsuch models\b|^Appendices ", line
        ):
            continue
        if re.search(rf"\b(?:{pattern})\b", line, re.I) and len(line.split()) >= 6:
            matches.append(line)
    return sorted(matches, key=lambda line: -detail_score(line, criterion))
