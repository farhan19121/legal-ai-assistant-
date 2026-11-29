"""Build the local legal vector database.

First build (empty DB folder):      python ingest.py
Rebuild an existing index:          set REBUILD=1  (PowerShell: $env:REBUILD="1"; python ingest.py)
Build a variant for experiments:    set LEGAL_DB_DIR, CHUNK_SIZE, CHUNK_OVERLAP before running.

Put PDFs / .txt files of statutes and judgments inside the data/ folder first.

Safety: ingest.py REFUSES to run into a non-empty index unless REBUILD=1. Previously every run
appended the same chunks again, which silently created duplicates that crowd out the top-k.
"""
import glob
import hashlib
import json
import os
import re
import shutil
import time
from datetime import datetime

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from legal_tools import DB_DIR, EMBED_MODEL, EMBED_PROVIDER, NVIDIA_EMBED_MODEL, get_embeddings

load_dotenv()

DATA_DIR = "data"
BATCH = 40  # chunks per embedding request
# Pause between batches. Gemini's free tier allows only 100 embed requests/minute, so it needs a long
# pause; NVIDIA needs far less. Override with INGEST_SLEEP (seconds). Rate-limit errors are also retried.
SLEEP_S = float(os.getenv("INGEST_SLEEP", "30" if EMBED_PROVIDER == "gemini" else "2"))
RATE_LIMIT_MARKERS = ("429", "resource_exhausted", "rate limit", "too many requests")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
REBUILD = os.getenv("REBUILD", "0") == "1"


def load_documents():
    docs = []
    for path in glob.glob(os.path.join(DATA_DIR, "**", "*.pdf"), recursive=True):
        try:
            pages = PyPDFLoader(path).load()
        except Exception as exc:
            print(f"Skipping {path}: {exc}")
            continue
        for p in pages:
            p.metadata["source_name"] = os.path.splitext(os.path.basename(path))[0]
            p.metadata["page"] = int(p.metadata.get("page", 0)) + 1
        docs.extend(pages)
    for path in glob.glob(os.path.join(DATA_DIR, "**", "*.txt"), recursive=True):
        if os.path.basename(path).lower().startswith("readme"):
            continue
        loaded = TextLoader(path, encoding="utf-8").load()
        for p in loaded:
            p.metadata["source_name"] = os.path.splitext(os.path.basename(path))[0]
            p.metadata["page"] = 1
        docs.extend(loaded)
    return docs


def chunk_id(chunk) -> str:
    """Stable ID from source + page + text, so identical chunks can never be stored twice."""
    raw = f"{chunk.metadata['source_name']}|{chunk.metadata['page']}|{chunk.page_content}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def prepare_db_dir():
    """Refuse to append into an existing index; wipe it only when REBUILD=1."""
    if os.path.isdir(DB_DIR) and os.listdir(DB_DIR):
        if not REBUILD:
            print(
                f"./{DB_DIR} already contains an index. Re-running would add duplicate chunks.\n"
                "To rebuild it from scratch set REBUILD=1, or point LEGAL_DB_DIR at a new folder."
            )
            return False
        try:
            shutil.rmtree(DB_DIR)
        except OSError as exc:
            print(f"Could not delete ./{DB_DIR} ({exc}). Close Streamlit/other programs using it "
                  "(OneDrive can also lock files) and try again.")
            return False
    return True


def add_with_retry(store, batch_chunks, batch_ids, max_tries=8):
    """Embed + store one batch. On a rate-limit error, wait and retry the SAME batch.
    A batch that fails during embedding stores nothing, so retrying cannot create duplicates."""
    for attempt in range(1, max_tries + 1):
        try:
            store.add_documents(batch_chunks, ids=batch_ids)
            return
        except Exception as exc:
            msg = str(exc)
            is_rate_limit = any(m in msg.lower() for m in RATE_LIMIT_MARKERS)
            if not is_rate_limit or attempt == max_tries:
                raise
            hint = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
            wait = float(hint.group(1)) + 5 if hint else min(120, 15 * attempt)
            print(f"  rate limited, waiting {wait:.0f}s (attempt {attempt}/{max_tries})")
            time.sleep(wait)


def main():
    docs = load_documents()
    if not docs:
        print(f"No PDFs/txt files found in ./{DATA_DIR}. Add some and run again.")
        return
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    ).split_documents(docs)

    unique = {}
    for c in chunks:
        unique.setdefault(chunk_id(c), c)
    removed = len(chunks) - len(unique)
    print(f"{len(docs)} pages -> {len(chunks)} chunks ({removed} exact duplicates dropped, "
          f"chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    # Test the embedding model BEFORE touching the existing index, so a retired model or a bad key
    # cannot leave you with an empty database.
    model_name = NVIDIA_EMBED_MODEL if EMBED_PROVIDER == "nvidia" else EMBED_MODEL
    print(f"Embedding with {EMBED_PROVIDER}: {model_name}")
    try:
        get_embeddings().embed_documents(["preflight check"])
    except Exception as exc:
        print(f"Embedding preflight FAILED. Your existing index was NOT touched.\n  {exc}")
        print("Run `python find_nvidia_embedding.py` to find a model your key can use, then set "
              "NVIDIA_EMBED_MODEL in .env.")
        return

    if not prepare_db_dir():
        return

    ids = list(unique.keys())
    chunks = list(unique.values())
    store = Chroma(persist_directory=DB_DIR, embedding_function=get_embeddings())
    for i in range(0, len(chunks), BATCH):
        add_with_retry(store, chunks[i : i + BATCH], ids[i : i + BATCH])
        print(f"  embedded {min(i + BATCH, len(chunks))}/{len(chunks)}")
        time.sleep(SLEEP_S)

    meta = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embed_provider": EMBED_PROVIDER,
        "embed_model": NVIDIA_EMBED_MODEL if EMBED_PROVIDER == "nvidia" else EMBED_MODEL,
        "pages": len(docs),
        "chunks": len(chunks),
        "duplicates_dropped": removed,
    }
    with open(os.path.join(DB_DIR, "index_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Done. Database saved in ./{DB_DIR}")


if __name__ == "__main__":
    main()
