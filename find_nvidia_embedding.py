"""List the NVIDIA embedding models your key can actually use.

The old default (nvidia/nv-embedqa-e5-v5) has been retired, so ingest.py fails with "[410] Gone".
Run from the lawai folder with the .venv active:   python find_nvidia_embedding.py
Then put a working id in .env as NVIDIA_EMBED_MODEL=...  and re-run ingest with REBUILD=1.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import requests
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

load_dotenv()
KEY = os.getenv("NVIDIA_API_KEY")
BASE = "https://integrate.api.nvidia.com/v1"

if not KEY:
    raise SystemExit("NVIDIA_API_KEY is not set in .env")

# Newest first. The older ones are included so you can see which are retired.
KNOWN = [
    "nvidia/llama-nemotron-embed-1b-v2",
    "nvidia/llama-3.2-nv-embedqa-1b-v2",
    "nvidia/nv-embedqa-mistral-7b-v2",
    "nvidia/nv-embedqa-e5-v5",
]

listed = []
try:
    resp = requests.get(f"{BASE}/models", headers={"Authorization": f"Bearer {KEY}"}, timeout=30)
    print("GET /models ->", resp.status_code)
    if resp.status_code == 200:
        listed = sorted(m["id"] for m in resp.json().get("data", []) if "embed" in m["id"].lower())
        print(f"{len(listed)} embedding-like models listed")
    else:
        print(resp.text[:300])
except Exception as exc:
    print("Could not list models:", exc)

cands = list(dict.fromkeys(listed + KNOWN))
print(f"testing {len(cands)} candidates...\n")


def test(model_id):
    try:
        emb = NVIDIAEmbeddings(model=model_id, truncate="END")
        doc = emb.embed_documents(["Section 69 limitation period"])
        qry = emb.embed_query("What is the limitation period?")
        return model_id, f"OK  dim={len(doc[0])}/{len(qry)}"
    except Exception as exc:
        return model_id, "FAIL " + str(exc).replace("\n", " ")[:90]


with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(test, cands))

for model_id, status in results:
    print(f"{status:60} {model_id}")

working = [m for m, s in results if s.startswith("OK")]
print("\nWORKING:")
for m in working:
    print("  ", m)
if working:
    print(f"\nAdd to .env:  NVIDIA_EMBED_MODEL={working[0]}")
else:
    print("   none found. Check your key on build.nvidia.com, or set EMBED_PROVIDER=gemini and use "
          "the retry-enabled ingest.py with a paid or fresh-quota Gemini key.")
