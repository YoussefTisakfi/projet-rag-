"""Embeddings + base vectorielle ChromaDB (persistée sur disque)."""

from __future__ import annotations

import math
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .config import settings


class E5Embeddings(Embeddings):
    """Les modèles E5 attendent les préfixes "query: " et "passage: " pour bien fonctionner."""

    def __init__(self, base: Embeddings):
        self.base = base

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.base.embed_documents([f"passage: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.base.embed_query(f"query: {text}")


@lru_cache(maxsize=4)
def get_embeddings(model_name: str | None = None) -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings

    name = model_name or settings.embedding_model
    base = HuggingFaceEmbeddings(model_name=name, encode_kwargs={"normalize_embeddings": True})
    return E5Embeddings(base) if "e5" in name.lower() else base


@lru_cache(maxsize=4)
def get_vectorstore(collection_name: str | None = None):
    from langchain_chroma import Chroma

    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection_name or settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[Document]) -> int:
    """Ajoute les passages ; ceux déjà présents (même chunk_id) sont ignorés."""
    if not chunks:
        return 0
    vs = get_vectorstore()
    ids = [c.metadata["chunk_id"] for c in chunks]
    existing = set(vs.get(ids=ids, include=[])["ids"])
    new = [(i, c) for i, c in zip(ids, chunks) if i not in existing]
    if new:
        vs.add_documents([c for _, c in new], ids=[i for i, _ in new])
        reset_bm25()
    return len(new)


@lru_cache(maxsize=2)
def get_reranker(model_name: str | None = None):
    name = model_name if model_name is not None else settings.rerank_model
    if not name:
        return None
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name, max_length=512)


def rerank(query: str, candidates: list[Document], k: int) -> list[tuple[Document, float]]:
    """Reclasse les candidats avec un cross-encoder : il lit la question ET le passage ensemble,
    ce qui est plus précis que la seule distance entre vecteurs (mais plus coûteux, d'où FETCH_K limité)."""
    model = get_reranker()
    if model is None or not candidates:
        return [(d, 0.0) for d in candidates[:k]]
    logits = model.predict([(query, d.page_content) for d in candidates])
    scores = (1 / (1 + math.exp(-float(x))) for x in logits)  # sigmoïde → score 0..1
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return ranked[:k]


_bm25 = None  # index BM25 en mémoire, reconstruit quand la base change (voir hybrid.py)


def get_bm25():
    global _bm25
    if _bm25 is None:
        from .hybrid import BM25Index

        data = get_vectorstore().get(include=["documents", "metadatas"])
        docs = [Document(page_content=t, metadata=m) for t, m in zip(data["documents"], data["metadatas"])]
        _bm25 = BM25Index(docs)
    return _bm25


def reset_bm25() -> None:
    global _bm25
    _bm25 = None


def search(
    query: str, k: int | None = None, source: str | None = None, use_rerank: bool = True,
    hybrid: bool | None = None,
) -> list[tuple[Document, float]]:
    """Retourne les k passages les plus pertinents avec un score (0..1, plus haut = mieux).

    Pipeline : candidats vectoriels (+ candidats BM25 si HYBRID_SEARCH) → fusion RRF → re-ranking."""
    vs = get_vectorstore()
    flt = {"source": source} if source else None
    k = k or settings.top_k
    hybrid = settings.hybrid_search if hybrid is None else hybrid
    do_rerank = use_rerank and bool(settings.rerank_model)

    if not hybrid:
        if do_rerank:
            candidates = vs.similarity_search(query, k=max(settings.fetch_k, k), filter=flt)
            return rerank(query, candidates, k)
        return vs.similarity_search_with_relevance_scores(query, k=k, filter=flt)

    from .hybrid import reciprocal_rank_fusion

    n = max(settings.fetch_k, k)
    vector_hits = vs.similarity_search(query, k=n, filter=flt)
    bm25_hits = [d for d, _ in get_bm25().search(query, k=n, source=source)]
    fused = reciprocal_rank_fusion([vector_hits, bm25_hits])[:n]
    if do_rerank:
        return rerank(query, [d for d, _ in fused], k)
    top = fused[0][1] if fused else 1.0
    return [(d, s / top) for d, s in fused[:k]]  # score RRF ramené sur 0..1


def warm_up() -> None:
    """Charge embeddings + re-ranker (le 1er chargement prend du temps sur CPU)."""
    get_vectorstore()
    get_embeddings().embed_query("échauffement")
    if settings.hybrid_search:
        get_bm25()
    if settings.rerank_model:
        get_reranker().predict([("a", "b")])


def list_sources() -> list[str]:
    data = get_vectorstore().get(include=["metadatas"])
    return sorted({m.get("source", "?") for m in data["metadatas"]})


def get_source_chunks(source: str) -> list[Document]:
    data = get_vectorstore().get(where={"source": source}, include=["documents", "metadatas"])
    docs = [Document(page_content=t, metadata=m) for t, m in zip(data["documents"], data["metadatas"])]
    return sorted(docs, key=lambda d: (d.metadata.get("page") or 0, d.metadata.get("chunk_index") or 0))


def delete_source(source: str, actor: str = "user") -> None:
    from .audit import log_action

    get_vectorstore().delete(where={"source": source})
    reset_bm25()
    log_action("index.delete_source", actor=actor, source=source)
