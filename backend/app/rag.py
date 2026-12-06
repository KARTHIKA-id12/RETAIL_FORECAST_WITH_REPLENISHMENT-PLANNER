"""Vector RAG over policy documents: LangChain text splitter + ChromaDB + sentence-transformers embeddings."""
import hashlib
import re

from . import config as C
from .guardrails import sanitize_doc

_store = None


def _chunks() -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=450,
        chunk_overlap=60,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    out = []
    for f in sorted(C.POLICY_DIR.glob("*.md")):
        raw = f.read_text(encoding="utf-8")
        for block in re.split(r"\n(?=## )", raw):
            clean = sanitize_doc(block).strip()
            if len(clean) <= 30:
                continue
            first_line = clean.splitlines()[0].lstrip("# ").strip()
            for piece in splitter.split_text(clean):
                piece = piece.strip()
                if len(piece) > 30:
                    out.append({"source": f.name, "section": first_line[:80], "text": piece})
    return out


def _fingerprint(chunks: list[dict]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(f"{c['source']}|{c['section']}|{c['text']}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def _tok(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", s.lower()))


class PolicyStore:
    def __init__(self):
        self.chunks = _chunks()
        self.fingerprint = _fingerprint(self.chunks)
        self.col = None
        self.backend = "keyword"
        self.error = None
        try:
            import chromadb
            from chromadb.config import Settings
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

            client = chromadb.PersistentClient(path=C.CHROMA_DIR, settings=Settings(anonymized_telemetry=False))
            try:
                ef = SentenceTransformerEmbeddingFunction(model_name=C.EMBED_MODEL, local_files_only=True)
            except Exception:
                ef = SentenceTransformerEmbeddingFunction(model_name=C.EMBED_MODEL)
            name = "policies_" + re.sub(r"[^a-z0-9]+", "_", C.EMBED_MODEL.lower())[-32:].strip("_") + f"_{self.fingerprint[:8]}"
            self.col = client.get_or_create_collection(
                name,
                embedding_function=ef,
                metadata={"hnsw:space": "cosine"},
            )
            if self.col.count() != len(self.chunks) and self.chunks:
                self.col.upsert(
                    ids=[f"c{i}" for i in range(len(self.chunks))],
                    documents=[c["text"] for c in self.chunks],
                    metadatas=[{"source": c["source"], "section": c["section"]} for c in self.chunks],
                )
            self.backend = "chromadb+" + C.EMBED_MODEL.split("/")[-1]
        except Exception as e:
            self.col = None
            self.error = f"{type(e).__name__}: {e}"[:240]

    def search(self, query: str, k: int = 3) -> list[dict]:
        if self.col is not None and self.chunks:
            try:
                n = min(k, len(self.chunks))
                r = self.col.query(query_texts=[query], n_results=n, include=["documents", "metadatas", "distances"])
                docs = r["documents"][0]
                metas = r["metadatas"][0]
                dists = (r.get("distances") or [[0.0] * len(docs)])[0]
                results = []
                for d, m, dist in zip(docs, metas, dists):
                    results.append({
                        "source": m["source"],
                        "section": m.get("section", ""),
                        "text": sanitize_doc(d),
                        "score": round(max(0.0, 1.0 - float(dist)), 3),
                    })
                return results
            except Exception as e:
                self.col = None
                self.backend = "keyword"
                self.error = f"{type(e).__name__}: {e}"[:240]

        q = _tok(query)
        scored = sorted(self.chunks, key=lambda c: -len(q & _tok(c["text"])))
        out = []
        for c in scored[:k]:
            overlap = len(q & _tok(c["text"]))
            if overlap:
                out.append({
                    "source": c["source"],
                    "section": c["section"],
                    "text": c["text"],
                    "score": round(overlap / max(len(q), 1), 3),
                })
        return out


def store(refresh: bool = False) -> PolicyStore:
    global _store
    if _store is None or refresh:
        _store = PolicyStore()
    return _store


CORE_POLICIES = {
    "inventory_policy.md",
    "replenishment_guidelines.md",
    "supplier_info.md",
    "transfer_economics.md",
    "rbac_governance.md",
}


def list_policies() -> list[dict]:
    st = store()
    out = []
    for f in sorted(C.POLICY_DIR.glob("*.md")):
        out.append({
            "filename": f.name,
            "bytes": f.stat().st_size,
            "chunks": sum(1 for c in st.chunks if c["source"] == f.name),
            "core": f.name in CORE_POLICIES,
        })
    return out


def save_policy(filename: str, content: str) -> dict:
    clean_name = filename.strip().split("/")[-1].split("\\")[-1]
    if not re.match(r"^[A-Za-z0-9_-]{2,60}\.md$", clean_name):
        raise ValueError("Filename must be alphanumeric/underscore/hyphen ending in .md")
    sanitized = sanitize_doc(content).strip()
    if len(sanitized) < 30:
        raise ValueError("Policy document content is too short after sanitization (min 30 chars)")
    target = C.POLICY_DIR / clean_name
    target.write_text(sanitized + "\n", encoding="utf-8")
    st = store(refresh=True)
    return {"filename": clean_name, "backend": st.backend, "total_chunks": len(st.chunks)}


def delete_policy(filename: str) -> dict:
    clean_name = filename.strip().split("/")[-1].split("\\")[-1]
    if clean_name in CORE_POLICIES:
        raise ValueError("Core policy documents cannot be deleted")
    target = C.POLICY_DIR / clean_name
    if not target.exists():
        raise FileNotFoundError(clean_name)
    target.unlink()
    st = store(refresh=True)
    return {"deleted": clean_name, "backend": st.backend, "total_chunks": len(st.chunks)}
