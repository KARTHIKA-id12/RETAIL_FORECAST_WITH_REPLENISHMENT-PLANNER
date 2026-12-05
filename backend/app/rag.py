"""RAG over policy documents: ChromaDB + open-source sentence-transformers embeddings, with keyword scoring as a fallback."""
import re

from . import config as C
from .guardrails import sanitize_doc

_store = None


def _chunks():
    out = []
    for f in sorted(C.POLICY_DIR.glob("*.md")):
        for block in re.split(r"\n(?=## )", f.read_text()):
            text = sanitize_doc(block).strip()
            if len(text) > 30:
                out.append({"source": f.name, "text": text})
    return out


def _tok(s):
    return set(re.findall(r"[a-z0-9]{3,}", s.lower()))


class PolicyStore:
    def __init__(self):
        self.chunks = _chunks()
        self.col = None
        self.backend = "keyword"
        try:  # semantic search when chromadb and the embedding model are available
            import chromadb
            from chromadb.config import Settings
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
            client = chromadb.PersistentClient(path=C.CHROMA_DIR, settings=Settings(anonymized_telemetry=False))
            ef = SentenceTransformerEmbeddingFunction(model_name=C.EMBED_MODEL)
            name = "policies_" + re.sub(r"[^a-z0-9]+", "_", C.EMBED_MODEL.lower())[-40:].strip("_")
            self.col = client.get_or_create_collection(name, embedding_function=ef)
            if self.col.count() != len(self.chunks):
                self.col.upsert(ids=[f"c{i}" for i in range(len(self.chunks))],
                                documents=[c["text"] for c in self.chunks],
                                metadatas=[{"source": c["source"]} for c in self.chunks])
            self.backend = "chromadb+" + C.EMBED_MODEL.split("/")[-1]
        except Exception:
            self.col = None

    def search(self, query: str, k: int = 2):
        if self.col is not None:
            try:
                r = self.col.query(query_texts=[query], n_results=k)
                return [{"source": m["source"], "text": sanitize_doc(d)}
                        for d, m in zip(r["documents"][0], r["metadatas"][0])]
            except Exception:
                self.col, self.backend = None, "keyword"
        q = _tok(query)
        scored = sorted(self.chunks, key=lambda c: -len(q & _tok(c["text"])))
        return [c for c in scored[:k] if q & _tok(c["text"])]


def store() -> PolicyStore:
    global _store
    if _store is None:
        _store = PolicyStore()
    return _store
