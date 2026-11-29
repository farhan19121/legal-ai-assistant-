"""Export every chunk in the index to evals/chunks_dump.jsonl (read-only, no API calls).
    python evals/dump_chunks.py [--db legal_db]
Used to re-check golden labels against the REAL chunk text."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser()
ap.add_argument("--db", default="legal_db")
args = ap.parse_args()
os.environ["LEGAL_DB_DIR"] = str(ROOT / args.db)

import legal_tools  # noqa: E402

data = legal_tools._get_vectorstore()._collection.get(include=["documents", "metadatas"])
out = ROOT / "evals" / "chunks_dump.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for doc, m in zip(data["documents"], data["metadatas"]):
        f.write(json.dumps({"source": m["source_name"], "page": int(m["page"]), "text": doc}, ensure_ascii=False) + "\n")
print(f"wrote {len(data['documents'])} chunks -> {out}")
