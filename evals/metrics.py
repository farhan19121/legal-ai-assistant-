"""Retrieval metrics. A 'hit' = right source + page (within tolerance) AND the anchor text is in the chunk."""
import math
import re


def norm(s: str) -> str:
    """Case-, whitespace- and quote-insensitive form (PDF extraction adds odd spaces)."""
    s = (s or "").lower()
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')):
        s = s.replace(a, b)
    return re.sub(r"\s+", "", s)


def anchors_of(rel: dict) -> list:
    a = rel.get("anchor_text", "")
    a = [a] if isinstance(a, str) else list(a or [])
    return [x for x in a if x]


def page_ok(hit: dict, rel: dict, page_tol: int = 0) -> bool:
    return hit["source"] == rel["source_name"] and abs(int(hit["page"]) - int(rel["page"])) <= page_tol


def matches(hit: dict, rel: dict, page_tol: int = 0) -> bool:
    """Strict match: page AND anchor."""
    if not page_ok(hit, rel, page_tol):
        return False
    anchors = anchors_of(rel)
    if not anchors:
        return True
    text = norm(hit["text"])
    return any(norm(a) in text for a in anchors)


def is_distractor(hit: dict, distractors: list) -> bool:
    for d in distractors or []:
        pages = d.get("pages") or ([d["page"]] if "page" in d else None)
        if hit["source"] == d["source_name"] and (pages is None or int(hit["page"]) in pages):
            return True
    return False


def score_item(item: dict, hits: list, k: int, page_tol: int = 0) -> dict:
    hits = hits[:k]
    rel = item.get("relevant", [])
    texts = [norm(h["text"]) for h in hits]
    out = {
        "id": item["id"], "category": item["category"], "query": item["query"],
        "negative": not rel, "n_returned": len(hits),
        "best_score": hits[0]["score"] if hits else None,
        "dup_rate": round(1 - len(set(texts)) / len(texts), 3) if texts else 0.0,
    }
    if not rel:
        return out

    strict_first = loose_first = None
    covered = set()
    flags = []
    for rank, h in enumerate(hits, 1):
        hit_any = False
        for j, r in enumerate(rel):
            if page_ok(h, r, page_tol) and loose_first is None:
                loose_first = rank
            if matches(h, r, page_tol):
                covered.add(j)
                hit_any = True
                strict_first = strict_first or rank
        flags.append(hit_any)

    dcg = sum(1 / math.log2(i + 1) for i, f in enumerate(flags, 1) if f)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    first_distractor = next((i for i, h in enumerate(hits, 1) if is_distractor(h, item.get("distractors"))), None)
    out.update(
        rank=strict_first, loose_rank=loose_first,
        mrr=(1 / strict_first if strict_first else 0.0),
        recall=len(covered) / len(rel),
        ndcg=(dcg / ideal if ideal else 0.0),
        # stale/TOC page ranked above the first correct hit (or correct hit missing while distractor present)
        distractor_first=bool(item.get("distractors")) and first_distractor is not None
                         and (strict_first is None or first_distractor < strict_first),
        has_distractors=bool(item.get("distractors")),
    )
    return out


def summarize(rows: list, k: int) -> dict:
    pos = [r for r in rows if not r["negative"]]
    neg = [r for r in rows if r["negative"]]
    s = {"n": len(rows)}
    if pos:
        for n in (1, 3, 6, 10):
            if n <= k:
                s[f"hit@{n}"] = round(sum(1 for r in pos if r["rank"] and r["rank"] <= n) / len(pos), 3)
        s["mrr"] = round(sum(r["mrr"] for r in pos) / len(pos), 3)
        s[f"recall@{k}"] = round(sum(r["recall"] for r in pos) / len(pos), 3)
        s[f"ndcg@{k}"] = round(sum(r["ndcg"] for r in pos) / len(pos), 3)
        s["loose_hit@k"] = round(sum(1 for r in pos if r["loose_rank"]) / len(pos), 3)
        s["dup_rate"] = round(sum(r["dup_rate"] for r in pos) / len(pos), 3)
        d = [r for r in pos if r["has_distractors"]]
        if d:
            s["distractor_first_rate"] = round(sum(1 for r in d if r["distractor_first"]) / len(d), 3)
    if neg:
        s["neg_best_dist_avg"] = round(sum(r["best_score"] for r in neg if r["best_score"] is not None) / len(neg), 3)
    return s


def threshold_report(rows: list) -> dict | None:
    """Can a distance cutoff separate answerable from unanswerable queries? (Chroma score = distance, lower = closer.)"""
    pos = [r["best_score"] for r in rows if not r["negative"] and r["best_score"] is not None]
    neg = [r["best_score"] for r in rows if r["negative"] and r["best_score"] is not None]
    if not pos or not neg:
        return None
    best = None
    for t in sorted(set(pos + neg)):
        kept = sum(1 for x in pos if x <= t) / len(pos)       # answerable queries still answered
        rejected = sum(1 for x in neg if x > t) / len(neg)    # unanswerable queries correctly refused
        bal = (kept + rejected) / 2
        if best is None or bal > best["balanced_acc"]:
            best = {"threshold": round(t, 4), "pos_kept": round(kept, 3), "neg_rejected": round(rejected, 3), "balanced_acc": round(bal, 3)}
    return best
