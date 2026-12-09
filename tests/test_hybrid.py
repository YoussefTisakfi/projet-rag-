"""Tests de la recherche hybride (BM25 + RRF) et du corpus AjiparaAssist — hors ligne, sans modèle."""

from pathlib import Path

from langchain_core.documents import Document

from docagent.hybrid import BM25Index, reciprocal_rank_fusion, tokenize

ROOT = Path(__file__).resolve().parents[1]


def _doc(i, text, source="a.md"):
    return Document(page_content=text, metadata={"source": source, "chunk_id": f"c{i}"})


def test_tokenize_removes_accents_and_stopwords():
    assert tokenize("Le coût de GPT-3 et la vitamine C") == ["cout", "gpt-3", "vitamine"]
    assert tokenize("SPF 50") == ["spf", "50"]


def test_bm25_finds_exact_terms_and_filters_source():
    docs = [
        _doc(1, "Frais de livraison : 30 DH, offerts dès 595 DH.", "boutique.html"),
        _doc(2, "Le rétinol se met le soir, jamais pendant la grossesse.", "guide.pdf"),
        _doc(3, "Sérum Hyalu B5 de La Roche-Posay : 367 DH.", "catalogue.md"),
    ]
    idx = BM25Index(docs)
    assert idx.search("prix Hyalu B5", k=1)[0][0].metadata["source"] == "catalogue.md"
    assert idx.search("rétinol grossesse", k=1)[0][0].metadata["source"] == "guide.pdf"
    assert idx.search("livraison", k=3, source="guide.pdf") == []
    assert idx.search("le la de", k=3) == []  # que des mots vides


def test_rrf_promotes_documents_ranked_by_both_lists():
    a, b, c = _doc(1, "a"), _doc(2, "b"), _doc(3, "c")
    fused = reciprocal_rank_fusion([[a, b, c], [b, c]])
    assert [d.metadata["chunk_id"] for d, _ in fused] == ["c2", "c3", "c1"]
    assert fused[0][1] > fused[1][1] > fused[2][1]


def test_empty_index():
    assert BM25Index([]).search("vitamine", k=3) == []


def test_ajipara_corpus_retrieval_bm25():
    """Si le corpus a été construit (scripts/build_corpus_ajipara.py), BM25 seul doit déjà trouver
    la boutique pour une question de livraison et le catalogue pour un nom de produit."""
    corpus = ROOT / "data" / "ajipara"
    if not corpus.exists():
        return
    from docagent.chunking import split_documents
    from docagent.loaders import load_directory

    idx = BM25Index(split_documents(load_directory(corpus), 800, 120))
    assert idx.search("frais de livraison Casablanca", k=1)[0][0].metadata["source"] == "politique_boutique_ajipara.html"
    assert idx.search("Hyalu B5 La Roche-Posay prix", k=1)[0][0].metadata["source"] == "catalogue_serum.md"


def test_question_bank_similarity():
    from docagent.questions import load_bank, random_question, similar

    bank = load_bank(str(ROOT / "data" / "questions.json"))
    assert sum(len(v) for v in bank.values()) >= 80
    hits = similar("crème solaire pour peau grasse", k=3, bank=bank)
    assert hits and all("solaire" in q.lower() for _, q in hits[:2])
    q = "Peut-on utiliser du rétinol pendant la grossesse ?"
    assert all(h[1] != q for h in similar(q, k=5, exclude={q}, bank=bank))
    assert similar("", bank=bank) == []
    assert random_question(bank)[0] != "Hors corpus (test de refus)"


def test_truncate_web_article():
    from docagent.ingest import _truncate

    text = ("Paragraphe. " * 50 + "\n") * 40
    out = _truncate(text, 2000)
    assert len(out) <= 2000 and out.endswith("Paragraphe. ")
    assert _truncate("court", 2000) == "court"
