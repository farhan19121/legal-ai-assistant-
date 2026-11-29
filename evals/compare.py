"""Compare two result files: python evals/compare.py <old.json> <new.json>"""
import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
print("OLD:", a["config"]["tag"], a["config"].get("index_meta"))
print("NEW:", b["config"]["tag"], b["config"].get("index_meta"))
for key in ("hit@1", "hit@3", "hit@6", "mrr", "ndcg@6", "dup_rate"):
    x, y = a["summary"]["ALL"].get(key), b["summary"]["ALL"].get(key)
    if x is not None and y is not None:
        print(f"  {key:10} {x:>6} -> {y:>6}  ({y - x:+.3f})")
ra = {r["id"]: r for r in a["rows"]}
print("\nQuery-level changes (rank = position of first correct hit, None = miss):")
for r in b["rows"]:
    o = ra.get(r["id"])
    if o and not r["negative"] and o.get("rank") != r.get("rank"):
        print(f"  {r['id']:14} {o.get('rank')} -> {r.get('rank')} | {r['query'][:60]}")
