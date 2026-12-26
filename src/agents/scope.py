"""Choose a deliverable and constrain the plan before a model suggests tasks."""

import re
from datetime import date

from src.tools.dataset_queries import dataset_operations
from src.tools.paper_sections import paper_requirements

OBJECTIVES = {
    "overview": ["overview", "background", "key aspects", "limitations"],
    "deep": ["background", "methods", "findings", "limitations"],
    "comparison": ["alternatives", "trade-offs", "use cases"],
    "literature": ["methods", "findings", "limitations"],
    "document": ["direct evidence", "location"],
    "dataset": ["calculation", "data quality"],
    "factcheck": ["support", "counterevidence"],
    "current": ["event date", "development", "impact"],
    "technical": ["architecture", "implementation", "trade-offs"],
    "combined": ["local results", "comparison", "limitations"],
}


def research_scope(question, agents):
    text = question.lower().strip(" .?!")
    local = [a for a in agents if a in {"knowledge", "data_analysis"}]
    external = bool(re.search(r"\b(web|online|published|external|literature|academic)\b", text))
    only = re.search(r"\b(only|exclusively|without (?:the )?web)\b", text)
    files = bool(local and (not external or only))
    fact = re.match(r"^(?:is|are|did|does|do|can|verify|fact.check)\b", text) or re.search(
        r"\btest\b", text
    )
    comparison = re.search(r"\b(compare|contrast|versus|vs|differences?)\b", text)
    alternatives = []
    period = None
    if local and external and not only:
        kind = "combined"
    elif (fact or (not local and text.startswith("what was "))) and not text.startswith(
        "are these "
    ):
        kind = "factcheck"
    elif files:
        kind = (
            "combined" if len(local) > 1 else "dataset" if "data_analysis" in local else "document"
        )
    elif re.search(r"\b(latest|recent|current|today|this year|developments|what changed)\b", text):
        kind = "current"
        year = re.search(r"\b(?:19|20)\d{2}\b", text)
        period = int(year[0]) if year else date.today().year if "this year" in text else None
    elif re.search(r"\b(literature|papers|peer.reviewed|systematic review)\b", text):
        kind = "literature"
    elif comparison:
        kind = "comparison"
        names = re.split(r"\s+(?:for|in terms of|using)\s+", question, maxsplit=1, flags=re.I)[0]
        names = re.sub(r"^(?:compare|contrast|difference between)\s+", "", names, flags=re.I)
        alternatives = [
            s.strip(" .?")
            for s in re.split(r",\s*(?:and )?|\s+(?:and|versus|vs\.?)\s+", names, flags=re.I)
        ]
        if not 2 <= len(alternatives) <= 6 or not all(alternatives):
            alternatives = []
    elif re.search(r"\b(deep|in.depth|comprehensive|detailed)\b|^research ", text):
        kind = "deep"
    elif re.search(r"\b(implementation|architecture|implement|design|build|configure)\b", text):
        kind = "technical"
    else:
        kind = "overview"

    subject = re.sub(
        r"^(?:explain|what is|research|find|review papers on|conduct a literature review of) "
        r"(?:the )?",
        "",
        question.strip(" .?!"),
        flags=re.I,
    )
    subject = re.split(
        r",?\s+(?:including|in a new session|with citations)\b", subject, maxsplit=1, flags=re.I
    )[0]
    explicit = [
        part
        for part in (
            "history",
            "roles",
            "organization",
            "applications",
            "benefits",
            "risks",
            "limitations",
        )
        if re.search(rf"\b{part}\b", text)
    ]
    objectives = alternatives or explicit or OBJECTIVES[kind]
    if kind == "overview" and re.search(
        r"\b(agency|association|university|institute|company|organization|army|navy|"
        r"force|department|council|commission|ministry|foundation|bank)\b",
        subject,
        re.I,
    ):
        objectives = list(
            dict.fromkeys(["overview", *(explicit or ["history", "roles", "organization"])])
        )
    criteria, deliverables = paper_requirements(question) if kind == "document" else ([], [])
    operations = dataset_operations(question) if kind == "dataset" else []
    if criteria or operations:
        objectives = list(dict.fromkeys([*criteria, *deliverables, *operations, *explicit]))
    return dict(
        criteria=criteria,
        operations=operations,
        contract=kind,
        subject=subject,
        period=period,
        objectives=objectives,
        alternatives=alternatives,
        depth="brief"
        if re.search(r"\b(brief|short|concise)\b", text)
        else "detailed"
        if kind == "deep"
        else "standard",
    )


def scoped_agents(question, agents, brief):
    """Apply source constraints to both the plan and its refinements."""
    text = question.lower()
    kind = brief["contract"]
    local = [a for a in agents if a in {"knowledge", "data_analysis"}]
    if re.search(r"\b(?:web only|only (?:the )?web)\b", text):
        return [a for a in agents if a == "web"]
    if re.search(r"\b(?:papers only|only (?:academic )?papers)\b", text):
        return [a for a in agents if a == "academic"]
    if re.search(
        r"\b(?:files?|uploads?|documents?|datasets?|csv) only\b|\bonly "
        r"(?:my |the )?(?:uploaded|attached|documents?|files?|dataset|csv)\b",
        text,
    ):
        return local
    if kind in {"dataset", "document"} or (kind == "factcheck" and local):
        return local
    if (
        kind == "literature"
        and "benchmark" not in text
        and "academic" in agents
        and "web" not in text
    ):
        return ["academic"]
    if not local and "web" in agents:
        if (
            kind in {"current", "technical"}
            and not re.search(r"\b(report|blog|article)\b", text)
            or brief["alternatives"]
        ):
            return ["web"]
        if kind == "overview" and not re.search(r"\b(?:reports?|articles?|blog)\b", text):
            return ["web"]
    return agents
