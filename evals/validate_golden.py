"""Check the golden set against the REAL index before trusting any numbers.
    python evals/validate_golden.py [--db legal_db]
Flags: duplicate ids, pages missing from the index, anchors not found on that page,
and anchors that straddle two chunks (so a perfect retriever could never 'hit' them)."""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser()
ap.add_argument("--db", default="legal_db")
ap.add_argument("--golden", default=str(ROOT / "evals" / "golden.jsonl"))
args = ap.parse_args()
os.environ["LEGAL_DB_DIR"] = str(ROOT / args.db)

import legal_tools  # noqa: E402
from evals.metrics import anchors_of, norm  # noqa: E402

data = legal_tools._get_vectorstore()._collection.get(include=["documents", "metadatas"])
by_page = defaultdict(list)
for doc, m in zip(data["documents"], data["metadatas"]):
    by_page[(m["source_name"], int(m["page"]))].append(doc)
print(f"index: {len(data['documents'])} chunks across {len(by_page)} pages")

problems, seen = 0, set()
items = [json.loads(l) for l in open(args.golden, encoding="utf-8") if l.strip()]
for it in items:
    if it["id"] in seen:
        print("DUPLICATE ID", it["id"]); problems += 1
    seen.add(it["id"])
    if it["category"] != "negative" and not it.get("relevant"):
        print("NO LABELS on non-negative", it["id"]); problems += 1
    for r in it.get("relevant", []):
        chunks = by_page.get((r["source_name"], int(r["page"])))
        if not chunks:
            print(f"{it['id']}: no chunks for {r['source_name']!r} p.{r['page']}"); problems += 1
            continue
        anchors = anchors_of(r)
        page_blob = norm("".join(chunks))
        if anchors and not any(norm(a) in page_blob for a in anchors):
            print(f"{it['id']}: anchor not found anywhere on p.{r['page']}"); problems += 1
        elif anchors and not any(norm(a) in norm(c) for a in anchors for c in chunks):
            print(f"{it['id']}: anchor straddles two chunks on p.{r['page']}"); problems += 1
print(f"items: {len(items)} | problems: {problems}")
sys.exit(1 if problems else 0)
