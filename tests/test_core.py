"""Tests unitaires sans LLM ni modèle d'embedding (rapides, hors ligne)."""

from langchain_core.documents import Document

from docagent.chunking import split_documents
from docagent.loaders import clean_text, load_text


def test_clean_text_recomposes_latex_accents():
    assert clean_text("Les mod`eles") == "Les modèles"
    assert clean_text("D´eveloppement et d´eploiement") == "Développement et déploiement"
    assert clean_text("Le coˆut de l’entraˆınement") == "Le coût de l’entraînement"
    assert clean_text("fran¸cais, ﬁchier") == "français, fichier"
    assert clean_text("déjà propre") == "déjà propre"
from docagent.rag import Citation, extract_cited_numbers, finalize, infer_citations, is_refusal, source_label


def _cit(n, src, text):
    return Citation(n, src, None, src, text, 0.9)


def test_finalize_infers_citations_when_model_forgets():
    retrieved = [
        _cit(1, "a.md", "Le kit contient 38 tests : environnement, cadrage et historique Git."),
        _cit(2, "b.md", "La pharmacie utilise des règles métier pour les ordonnances."),
    ]
    ans = finalize("q", "Le kit contient 38 tests sur l'environnement, le cadrage et Git.", retrieved)
    assert ans.citations_inferred and [c.source for c in ans.citations] == ["a.md"]

    ans = finalize("q", "Le kit contient 38 tests [1].", retrieved)
    assert not ans.citations_inferred and [c.source for c in ans.citations] == ["a.md"]


def test_refusal_gets_no_inferred_citation():
    retrieved = [_cit(1, "a.md", "Les documents fournis traitent de Git.")]
    ans = finalize("q", "Les documents fournis ne contiennent pas cette information.", retrieved)
    assert ans.citations == [] and is_refusal(ans.text)
    assert infer_citations("", retrieved) == []


def test_split_keeps_metadata_and_ids():
    doc = Document(page_content="Phrase. " * 400, metadata={"source": "a.pdf", "page": 2})
    chunks = split_documents([doc], chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "a.pdf" and c.metadata["page"] == 2 for c in chunks)
    assert all(len(c.page_content) <= 200 for c in chunks)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(set(ids)) == len(ids)


def test_chunk_ids_are_stable():
    doc = Document(page_content="Bonjour le monde. " * 100, metadata={"source": "b.md"})
    a = [c.metadata["chunk_id"] for c in split_documents([doc], 150, 30)]
    b = [c.metadata["chunk_id"] for c in split_documents([doc], 150, 30)]
    assert a == b


def test_extract_cited_numbers():
    assert extract_cited_numbers("A [1]. B [2][3]. C [1, 4].") == [1, 2, 3, 4]
    assert extract_cited_numbers("Pas de citation.") == []


def test_source_label():
    assert source_label({"source": "x.pdf", "title": "x.pdf", "page": 3}) == "x.pdf, p. 3"
    assert source_label({"source": "x.pdf", "title": "Rapport"}) == "Rapport (x.pdf)"


def test_load_text(tmp_path):
    f = tmp_path / "note.md"
    f.write_text("# Titre\n\nContenu", encoding="utf-8")
    docs = load_text(f)
    assert docs[0].metadata["source"] == "note.md"
    assert "Contenu" in docs[0].page_content
