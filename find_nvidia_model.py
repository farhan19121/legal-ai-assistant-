"""List the chat models your NVIDIA key can actually use, and test which ones
support tool calling (which this project needs).

Run from the lawai folder with the .venv active:   python find_nvidia_model.py
It prints the working model ids at the end. Put one in .env as NVIDIA_MODEL=...
"""
import os
from concurrent.futures import ThreadPoolExecutor

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()
KEY = os.getenv("NVIDIA_API_KEY")
BASE = "https://integrate.api.nvidia.com/v1"

if not KEY:
    raise SystemExit("NVIDIA_API_KEY is not set in .env")

resp = requests.get(f"{BASE}/models", headers={"Authorization": f"Bearer {KEY}"}, timeout=30)
print("GET /models ->", resp.status_code)
if resp.status_code != 200:
    print(resp.text[:500])
    raise SystemExit(
        "Could not list models. If this is 401/403/410, regenerate the key at build.nvidia.com "
        "and make sure 'Public API Endpoints' is ticked."
    )

ids = sorted(m["id"] for m in resp.json().get("data", []))
print(f"{len(ids)} models listed")

KEEP = ("llama", "nemotron", "mistral", "mixtral", "qwen", "gpt-oss", "kimi", "deepseek", "gemma", "glm", "minimax", "phi")
SKIP = ("embed", "rerank", "reward", "guard", "vl", "vision", "safety", "clip", "parse", "retriev", "ocr", "translate")
cands = [i for i in ids if any(k in i.lower() for k in KEEP) and not any(s in i.lower() for s in SKIP)]
cands = cands[:30]
print(f"testing {len(cands)} candidates for tool calling (this can take a minute)...\n")


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def test(model_id):
    try:
        llm = ChatOpenAI(model=model_id, base_url=BASE, api_key=KEY, temperature=0, timeout=30, max_retries=0)
        r = llm.bind_tools([add]).invoke("What is 17 + 25? Use the tool.")
        return model_id, ("OK" if r.tool_calls else "no tool call")
    except Exception as exc:
        code = getattr(exc, "status_code", None)
        return model_id, f"error {code or type(exc).__name__}"


with ThreadPoolExecutor(max_workers=6) as pool:
    results = list(pool.map(test, cands))

for model_id, status in results:
    print(f"{status:14} {model_id}")

working = [m for m, s in results if s == "OK"]
print("\nWORKING (tool calling OK):")
for m in working:
    print("  ", m)
if not working:
    print("   none found. Check your key permissions on build.nvidia.com.")
