"""Step 0 sanity check of the index (read-only):  python evals/check_db.py [--db legal_db]"""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser()
ap.add_argument("--db", default="legal_db")
ap.add_argument("--sample", type=int, default=10)
args = ap.parse_args()
os.environ["LEGAL_DB_DIR"] = str(ROOT / args.db)

import legal_tools  # noqa: E402

col = legal_tools._get_vectorstore()._collection
data = col.get(include=["documents", "metadatas"])
print("chunks in DB :", col.count())
print("per source   :", dict(Counter(m["source_name"] for m in data["metadatas"])))
dupes = Counter(data["documents"])
extra = sum(c - 1 for c in dupes.values() if c > 1)
print("duplicate chunks (extra copies):", extra, "<-- should be 0; >0 means ingest.py ran more than once")
print("shortest chunks:", sorted(len(d) for d in data["documents"])[:5])
for doc, meta in list(zip(data["documents"], data["metadatas"]))[: args.sample]:
    print("\n---", meta["source_name"], "p.", meta["page"], "\n", doc[:300])
