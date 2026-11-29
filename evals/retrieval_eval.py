"""Retriever eval.  Example:
    python evals/retrieval_eval.py --db legal_db --split dev --tag baseline
Scores legal_tools.retrieve() (the SAME function the chatbot's tool uses) against evals/golden.jsonl.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--db", default="legal_db", help="index folder name under project root")
ap.add_argument("--k", type=int, default=6)
ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
ap.add_argument("--tag", default="run")
ap.add_argument("--page-tol", type=int, default=0, help="accept hits within +/- N pages")
ap.add_argument("--category", default=None)
ap.add_argument("--golden", default=str(ROOT / "evals" / "golden.jsonl"))
args = ap.parse_args()

db_path = (ROOT / args.db)
if not db_path.exists():
    sys.exit(f"Index folder not found: {db_path}")
os.environ["LEGAL_DB_DIR"] = str(db_path)  # must be set BEFORE importing legal_tools

import legal_tools  # noqa: E402
from evals.cache import CachedEmbeddings  # noqa: E402
from evals.metrics import score_item, summarize, threshold_report  # noqa: E402

ns = f"{legal_tools.EMBED_PROVIDER}:{legal_tools.EMBED_MODEL if legal_tools.EMBED_PROVIDER != 'nvidia' else legal_tools.NVIDIA_EMBED_MODEL}"
_orig_get_embeddings = legal_tools.get_embeddings
cached = None


def _cached_embeddings():
    global cached
    if cached is None:
        cached = CachedEmbeddings(_orig_get_embeddings(), ROOT / "evals" / ".embed_cache.json", ns)
    return cached


legal_tools.get_embeddings = _cached_embeddings

items = [json.loads(l) for l in open(args.golden, encoding="utf-8") if l.strip()]
if args.split != "all":
    items = [i for i in items if i.get("split", "dev") == args.split]
if args.category:
    items = [i for i in items if i["category"] == args.category]
if not items:
    sys.exit("No golden items selected.")

rows = []
try:
    for it in items:
        t0 = time.time()
        hits = legal_tools.retrieve(it["query"], k=args.k)
        row = score_item(it, hits, args.k, args.page_tol)
        row["latency_s"] = round(time.time() - t0, 3)
        row["top3"] = [(h["source"][:28], h["page"], round(h["score"], 3)) for h in hits[:3]]
        rows.append(row)
finally:
    if cached:
        cached.flush()

by_cat = defaultdict(list)
for r in rows:
    by_cat[r["category"]].append(r)
summary = {"ALL": summarize(rows, args.k), **{c: summarize(v, args.k) for c, v in sorted(by_cat.items())}}
thr = threshold_report(rows)

meta_path = db_path / "index_meta.json"
config = {
    "db": args.db, "k": args.k, "split": args.split, "page_tol": args.page_tol, "embedding": ns,
    "tag": args.tag, "time": datetime.now().isoformat(timespec="seconds"),
    "index_meta": json.loads(meta_path.read_text()) if meta_path.exists() else None,
}
out = ROOT / "evals" / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_{args.tag}.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"config": config, "summary": summary, "threshold": thr, "rows": rows}, indent=2))

print(f"\nRun: {args.tag} | db={args.db} | k={args.k} | split={args.split} | items={len(rows)}\n")
for name, s in summary.items():
    print(f"{name:13}", s)
if thr:
    print("\nBest distance cutoff for refusing unanswerable queries:", thr)
print("\nMISSES (strict):")
for r in rows:
    if not r["negative"] and not r["rank"]:
        print(f"  {r['id']:14} loose_rank={r['loose_rank']} | {r['query'][:55]} | top3={r['top3']}")
stale = [r for r in rows if r.get("distractor_first")]
if stale:
    print("\nDISTRACTOR (stale/TOC page) ranked above the right answer:", [r["id"] for r in stale])
print("\nsaved ->", out)
