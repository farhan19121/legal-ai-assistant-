"""Quick check that the NVIDIA key, model, speed and tool calling all work.

Run from the lawai folder with the .venv active:   python test_nvidia.py
"""
import os
import time

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()

model = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
print("model:", model)
print("NVIDIA_API_KEY set:", bool(os.getenv("NVIDIA_API_KEY")))


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


llm = ChatOpenAI(
    model=model,
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY"),
    temperature=0,
    timeout=60,
    max_retries=0,
)

t = time.time()
r = llm.invoke("Reply with the single word: ok")
print(f"plain call: {r.content!r} in {time.time() - t:.1f}s")

t = time.time()
r = llm.bind_tools([add]).invoke("What is 17 + 25? Use the tool.")
print(f"tool call: {r.tool_calls} in {time.time() - t:.1f}s")
if not r.tool_calls:
    print("WARNING: this model did not call the tool. Pick a model with tool-calling support.")
