"""Regression guard.  python evals/check_thresholds.py [result.json]   (defaults to the newest result)
Reads evals/thresholds.json; null values are skipped. Exit code 1 if any metric is below its floor."""
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
files = sorted((here / "results").glob("*.json"))
path = Path(sys.argv[1]) if len(sys.argv) > 1 else (files[-1] if files else None)
if not path:
    sys.exit("No result files found.")
summary = json.load(open(path))["summary"]["ALL"]
limits = {k: v for k, v in json.load(open(here / "thresholds.json")).items() if not k.startswith("_")}
failed = False
for metric, floor in limits.items():
    if floor is None:
        print(f"skip  {metric}: no floor set yet")
        continue
    val = summary.get(metric)
    ok = val is not None and val >= floor
    failed |= not ok
    print(f"{'PASS' if ok else 'FAIL'}  {metric}: {val} (floor {floor})")
sys.exit(1 if failed else 0)
