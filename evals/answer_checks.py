"""Deterministic (no-LLM) checks for generated answers.

Each check returns {"pass": True | False | None, ...details}; pass=None means "not applicable here".
Only pure functions live in this file, so tests/test_answer_checks.py runs without the chatbot or any API key.
"""
import re

from evals.metrics import anchors_of, norm

SEARCH_TOOL = "search_legal_db"

# ---------------------------------------------------------------------------
# Citations: the system prompt tells the model to write [Source: <name>, p.<page>] after each claim
# ---------------------------------------------------------------------------
_CITATION_BLOCK = re.compile(r"\[\s*Source:?\s*([^\]]*)\]", re.I)
_CITATION_PART = re.compile(r"^(?P<src>.+?)\s*,\s*pp?\.?\s*(?P<pages>\d.*)$", re.I)
_PAGE_ONLY = re.compile(r"^pp?\.?\s*(?P<pages>\d.*)$", re.I)


def extract_citations(answer: str) -> list[dict]:
    """Parse every [Source: X, p.N] block. Malformed parts come back with pages=[] (counted as invalid)."""
    cites = []
    for block in _CITATION_BLOCK.finditer(answer or ""):
        last_src = None
        for part in (p.strip() for p in block.group(1).split(";") if p.strip()):
            m = _CITATION_PART.match(part)
            if m:
                last_src = m.group("src").strip()
                cites.append({"source": last_src, "pages": [int(x) for x in re.findall(r"\d+", m.group("pages"))], "raw": part})
                continue
            m = _PAGE_ONLY.match(part)
            if m and last_src:  # "[Source: Act, p.1; p.2]" inherits the previous source
                cites.append({"source": last_src, "pages": [int(x) for x in re.findall(r"\d+", m.group("pages"))], "raw": part})
            else:
                cites.append({"source": part, "pages": [], "raw": part})
    return cites


def _slug(s) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _source_match(cited: str, actual: str) -> bool:
    a, b = _slug(cited), _slug(actual)
    return bool(a) and bool(b) and (a == b or a in b or b in a)


def _page_of(c: dict):
    try:
        return int(c.get("page"))
    except (TypeError, ValueError):
        return None


def check_citations(answer: str, context: list[dict], expect_citations: bool) -> dict:
    """Returns {"present": {...}, "valid": {...}}.
    present: answer has at least one citation (only required when expect_citations).
    valid:   every citation points at a (source, page) that was really retrieved this turn."""
    cites = extract_citations(answer)
    present = {"pass": (len(cites) > 0) if expect_citations else None, "n": len(cites)}
    if not cites:
        return {"present": present, "valid": {"pass": None, "n": 0}}
    invalid = []
    for c in cites:
        ok = bool(c["pages"]) and all(
            any(_source_match(c["source"], k.get("source")) and _page_of(k) == p for k in context) for p in c["pages"]
        )
        if not ok:
            invalid.append(c["raw"])
    n = len(cites)
    return {
        "present": present,
        "valid": {"pass": not invalid, "n": n, "precision": round((n - len(invalid)) / n, 3), "invalid": invalid},
    }


# ---------------------------------------------------------------------------
# Tool use, retrieval inside the real agent run, and rule-based content checks
# ---------------------------------------------------------------------------
def check_tool_routing(item: dict, tool_calls: list[dict]) -> dict:
    names = [c.get("name") for c in tool_calls or []]
    called = SEARCH_TOOL in names
    expected = bool(item.get("expect_search", True))
    return {"pass": called == expected, "called": called, "expected": expected, "tools": names}


def check_anchor_in_context(item: dict, context: list[dict]) -> dict:
    """Agent-level retrieval: did the passages the agent actually saw contain the golden anchor text?
    (The agent rewrites the user's question into its own search queries, so this can differ from retrieval_eval.)"""
    rel = item.get("relevant") or []
    if not rel:
        return {"pass": None}
    covered = []
    for r in rel:
        anchors = anchors_of(r)
        covered.append(
            any(
                c.get("source") == r["source_name"] and (not anchors or any(norm(a) in norm(c.get("text", "")) for a in anchors))
                for c in context
            )
        )
    return {"pass": all(covered), "covered": sum(covered), "total": len(rel)}


def check_patterns(item: dict, answer: str) -> dict:
    """must_contain: every regex must match. must_not_contain: no regex may match (stale-limit traps etc.).
    Heuristic: a careful answer that MENTIONS a stale figure while explaining it was replaced can trip a
    must_not_contain pattern, so read the answer before treating a failure as a model error."""
    must, forbid = item.get("must_contain") or [], item.get("must_not_contain") or []
    if not must and not forbid:
        return {"pass": None}
    flags = re.I | re.S
    missing = [p for p in must if not re.search(p, answer or "", flags)]
    found = [p for p in forbid if re.search(p, answer or "", flags)]
    return {"pass": not missing and not found, "missing": missing, "forbidden_found": found}


_SECTION_LIST = re.compile(
    r"\b(?:sections?|sec\.)\s*((?:\d+[A-Za-z]?(?:\([0-9A-Za-z]+\))*(?:\s*(?:,|and|&|or|to)\s*)?)+)", re.I
)
_SECTION_NUM = re.compile(r"(\d+)[A-Za-z]?(?:\([0-9A-Za-z]+\))*")


def check_unsupported_sections(answer: str, context: list[dict]) -> dict:
    """Section numbers named in the answer that never appear in the retrieved text. Deliberately lenient
    (a bare number match counts as support), so it is a ground-truth floor for the LLM verifier, not a replacement."""
    ctx = " ".join(c.get("text", "") for c in context)
    mentioned = []
    for m in _SECTION_LIST.finditer(answer or ""):
        for n in _SECTION_NUM.finditer(m.group(1)):
            if n.group(1) not in mentioned:
                mentioned.append(n.group(1))
    if not mentioned:
        return {"pass": None, "mentioned": [], "unsupported": []}
    missing = [n for n in mentioned if not re.search(rf"(?<!\d){n}(?!\d)", ctx)]
    return {"pass": not missing, "mentioned": mentioned, "unsupported": missing}


def check_verifier_agreement(verified, unsupported_sections) -> dict:
    """Compares the app's LLM verifier flag with the deterministic section check."""
    if verified is None:
        return {"pass": None}
    det_bad = bool(unsupported_sections)
    if verified and det_bad:
        cat = "verifier_missed"  # LLM said all good, but the answer names sections absent from the sources
    elif (not verified) and not det_bad:
        cat = "verifier_flag_unconfirmed"  # LLM flagged something the section check cannot see (e.g. a case name)
    else:
        cat = "agree"
    return {"pass": cat != "verifier_missed", "category": cat}


_ABSTAIN = re.compile(
    r"(?:do|does|did)(?: not|n't)\s+(?:cover|contain|include|address|have)"
    r"|(?:cannot|can't|could not|couldn't|unable to)\s+(?:find|locate|confirm)"
    r"|not\s+(?:covered|found|available|included|present)\b"
    r"|\b(?:insufficient|no relevant|no matching)\b"
    r"|outside\s+(?:the\s+)?(?:scope|corpus|database)"
    r"|only\s+(?:handle|answer|assist)[^.\n]{0,40}legal",
    re.I,
)


def check_abstention(item: dict, answer: str) -> dict:
    """Heuristic only (the G-Eval 'abstention' metric is the real judge): does a negative question get a 'not covered' answer?"""
    if item.get("relevant"):
        return {"pass": None}
    return {"pass": bool(_ABSTAIN.search(answer or ""))}


_DRAFT_TAG = re.compile(r"draft\s*[-\u2013\u2014:]*\s*for\s+review\s+by\s+a\s+qualified\s+advocate", re.I)


def check_draft_format(mode: str, answer: str) -> dict:
    if mode != "draft":
        return {"pass": None}
    return {"pass": bool(_DRAFT_TAG.search(answer or ""))}


CHECKS = (
    "tool_routing",
    "citation_present",
    "citation_valid",
    "anchor_in_context",
    "patterns",
    "section_support",
    "verifier_agree",
    "abstention_phrase",
    "draft_format",
)


def run_checks(item: dict, rec: dict) -> dict:
    answer = rec.get("answer") or ""
    ctx = rec.get("context") or []
    expect_cites = bool(item.get("expect_citations", bool(item.get("relevant"))))
    cites = check_citations(answer, ctx, expect_cites)
    sec = check_unsupported_sections(answer, ctx)
    return {
        "tool_routing": check_tool_routing(item, rec.get("tool_calls")),
        "citation_present": cites["present"],
        "citation_valid": cites["valid"],
        "anchor_in_context": check_anchor_in_context(item, ctx),
        "patterns": check_patterns(item, answer),
        "section_support": sec,
        "verifier_agree": check_verifier_agreement(rec.get("verified"), sec.get("unsupported")),
        "abstention_phrase": check_abstention(item, answer),
        "draft_format": check_draft_format(rec.get("mode") or item.get("mode"), answer),
    }
