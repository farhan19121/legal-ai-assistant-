"""Disk cache for query embeddings so repeated eval runs don't hit Gemini rate limits."""
import hashlib
import json
import time
from pathlib import Path


class CachedEmbeddings:
    def __init__(self, base, path, namespace: str):
        self.base, self.path, self.ns = base, Path(path), namespace
        self.store = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.dirty = False

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.ns}|{text}".encode("utf-8")).hexdigest()

    def embed_query(self, text: str):
        key = self._key(text)
        if key not in self.store:
            for attempt in range(4):
                try:
                    self.store[key] = self.base.embed_query(text)
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt * 2)  # back off on rate limits
            self.dirty = True
        return self.store[key]

    def embed_documents(self, texts):  # not cached: evals never index documents
        return self.base.embed_documents(texts)

    def flush(self):
        if self.dirty:
            self.path.write_text(json.dumps(self.store))
            self.dirty = False
