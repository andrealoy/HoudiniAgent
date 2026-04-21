"""RAG retriever over the Houdini documentation in `docs/` (excluding node_dict).

Builds a FAISS vector store with OpenAI embeddings, cached on disk under
`.rag_cache/`. Subsequent runs reload the saved index instantly.

Usage:
    from src.rag import get_retriever
    docs = get_retriever().invoke("scatter points on a surface")
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


DOCS_ROOT = Path("docs")
EXCLUDE_DIRS = {"node_dict"}
CACHE_DIR = Path(".rag_cache") / "faiss_index"
EMBEDDINGS_MODEL = os.getenv("OPENAI_EMBEDDINGS_MODEL", "text-embedding-3-small")
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
TOP_K = 5


def _iter_doc_files(root: Path) -> list[Path]:
    """Recursively list .txt files under `docs/`, skipping EXCLUDE_DIRS."""
    out: list[Path] = []
    for path in root.rglob("*.txt"):
        if any(part in EXCLUDE_DIRS for part in path.parts):
            continue
        out.append(path)
    return out


def _load_documents() -> list[Document]:
    """Load every allowed doc file as a LangChain Document with category metadata."""
    docs: list[Document] = []
    for path in _iter_doc_files(DOCS_ROOT):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not text.strip():
            continue
        rel = path.relative_to(DOCS_ROOT)
        # First path component = category (SOP, DOP, HOU, ...).
        category = rel.parts[0] if rel.parts else "MISC"
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(rel),
                    "category": category,
                    "name": path.stem,
                },
            )
        )
    return docs


def _build_index() -> FAISS:
    print("[rag] Building FAISS index from docs/ ...")
    raw_docs = _load_documents()
    if not raw_docs:
        raise RuntimeError(f"No documents found under {DOCS_ROOT}/")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    print(f"[rag] {len(raw_docs)} files → {len(chunks)} chunks. Embedding...")
    embeddings = OpenAIEmbeddings(model=EMBEDDINGS_MODEL)
    store = FAISS.from_documents(chunks, embeddings)
    CACHE_DIR.parent.mkdir(parents=True, exist_ok=True)
    store.save_local(str(CACHE_DIR))
    print(f"[rag] Saved index to {CACHE_DIR}")
    return store


def _load_or_build_index() -> FAISS:
    embeddings = OpenAIEmbeddings(model=EMBEDDINGS_MODEL)
    if (CACHE_DIR / "index.faiss").exists():
        return FAISS.load_local(
            str(CACHE_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    return _build_index()


_VECTORSTORE: FAISS | None = None


def get_vectorstore() -> FAISS:
    """Return the process-wide FAISS store (built lazily, cached on disk)."""
    global _VECTORSTORE
    if _VECTORSTORE is None:
        _VECTORSTORE = _load_or_build_index()
    return _VECTORSTORE


CATEGORIES = ["ALL", "SOP", "DOP", "VOP", "LOP", "COP", "TOP", "ROP", "CHOP", "OBJ", "APEX", "HOU"]


def retrieve(query: str, k: int = TOP_K, categories: list[str] | None = None) -> list[Document]:
    """Similarity search over the Houdini docs.

    Args:
        query: search query text.
        k: number of results to return.
        categories: optional list of category names to restrict search to
                    (e.g. ["SOP", "DOP"]). None or ["ALL"] searches across all.
    """
    store = get_vectorstore()

    # No filter: plain similarity search.
    if not categories or categories == ["ALL"] or "ALL" in categories:
        return store.similarity_search(query, k=k)

    # With filter: over-fetch then post-filter (FAISS doesn't support native
    # metadata filters, so we fetch k * 10 and keep the top-k matching ones).
    filter_set = {c.upper() for c in categories}
    candidates = store.similarity_search(query, k=k * 10)
    filtered = [d for d in candidates if d.metadata.get("category", "").upper() in filter_set]
    return filtered[:k]


def format_snippets(docs: list[Document], max_chars_per_doc: int = 1000) -> str:
    """Pretty-print retrieved docs for inclusion in an LLM prompt."""
    parts: list[str] = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "?")
        cat = d.metadata.get("category", "?")
        name = d.metadata.get("name", "?")
        body = d.page_content.strip()
        if len(body) > max_chars_per_doc:
            body = body[:max_chars_per_doc] + " …[truncated]"
        parts.append(f"[{i}] ({cat}) {name} — {src}\n{body}")
    return "\n\n---\n\n".join(parts)
