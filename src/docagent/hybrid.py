"""Recherche hybride : BM25 (mots-clés) + vecteurs (sens), fusionnés par Reciprocal Rank Fusion.

Pourquoi : la recherche vectorielle comprend les reformulations (« coût » ≈ « prix ») mais rate parfois
les termes exacts (noms propres, sigles, chiffres : « GPT-3 », « TP1 », « 38 tests »). BM25 fait l'inverse.
On combine les deux listes avec la RRF (Cormack et al., 2009) : score(d) = Σ 1 / (rrf_k + rang(d)).
La RRF n'utilise que les rangs, donc pas besoin de normaliser des scores qui n'ont pas la même échelle.

Ce module ne dépend d'aucun modèle : il est testable hors ligne (tests/test_hybrid.py).
"""

from __future__ import annotations

import re
import unicodedata

from langchain_core.documents import Document

# Mots vides français/anglais courants : ils ne portent pas de sens pour la recherche par mots-clés.
STOPWORDS = set(
    """le la les l un une des du de d et ou en au aux a à ce ces cet cette qui que quoi dont où est sont
    être été pour par sur dans avec sans ne pas plus se sa son ses leur leurs il elle ils elles on nous vous
    je tu y quel quelle quels quelles comment pourquoi quand entre ainsi donc mais comme the of and to in is
    are for on with what how why""".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Minuscules, accents retirés, mots vides retirés. « Coût de GPT-3 » → ["cout", "gpt-3"]."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return [t for t in _TOKEN.findall(text) if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


def doc_key(doc: Document) -> str:
    return doc.metadata.get("chunk_id") or f"{doc.metadata.get('source')}|{doc.metadata.get('page')}|{doc.page_content[:80]}"


class BM25Index:
    """Index BM25 en mémoire sur les passages de la base (reconstruit quand la base change)."""

    def __init__(self, docs: list[Document]):
        from rank_bm25 import BM25Okapi

        self.docs = docs
        corpus = [tokenize(d.page_content) for d in docs]
        self.bm25 = BM25Okapi(corpus) if docs else None

    def search(self, query: str, k: int, source: str | None = None) -> list[tuple[Document, float]]:
        if self.bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(
            ((d, float(s)) for d, s in zip(self.docs, scores) if s > 0 and (source is None or d.metadata.get("source") == source)),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:k]


def reciprocal_rank_fusion(ranked_lists: list[list[Document]], rrf_k: int = 60) -> list[tuple[Document, float]]:
    """Fusionne plusieurs classements. Un passage bien classé dans les deux listes passe devant."""
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for ranking in ranked_lists:
        for rank, doc in enumerate(ranking, start=1):
            key = doc_key(doc)
            docs.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(docs[key], score) for key, score in fused]
