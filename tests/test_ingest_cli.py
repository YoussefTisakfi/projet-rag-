"""Tests de l'ingestion : chargeurs de fichiers, liste de liens, commande `python -m docagent.ingest`."""

from __future__ import annotations

import sys

from docagent import ingest, loaders, vectorstore
from docagent.audit import read_log


def test_loaders_html_markdown_and_directory(tmp_path):
    (tmp_path / "page.html").write_text(
        "<html><head><title>Livraison</title></head><body><article><h1>Livraison</h1>"
        "<p>Les frais de livraison sont de 30 DH partout au Maroc, offerts dès 595 DH d'achat. "
        "La commande arrive en 24 à 72 heures selon la ville.</p></article></body></html>",
        encoding="utf-8",
    )
    (tmp_path / "note.md").write_text("# Titre\n\nContenu de la note.", encoding="utf-8")
    (tmp_path / "ignore.xyz").write_text("format non pris en charge", encoding="utf-8")
    docs = loaders.load_directory(tmp_path)
    sources = sorted(d.metadata["source"] for d in docs)
    assert sources == ["note.md", "page.html"]
    html_doc = next(d for d in docs if d.metadata["source"] == "page.html")
    assert "30 DH" in html_doc.page_content


def test_load_pdf(tmp_path):
    import pymupdf

    pdf = tmp_path / "guide.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Le niacinamide reduit les rougeurs.")
    doc.new_page().insert_text((72, 72), "Le retinol s'applique le soir.")
    doc.save(pdf)
    pages = loaders.load_pdf(pdf)
    assert [p.metadata["page"] for p in pages] == [1, 2]
    assert "niacinamide" in pages[0].page_content


def test_read_web_sources(tmp_path):
    f = tmp_path / "sources.txt"
    f.write_text("# commentaire\nhttps://a.example/1\n\n  https://b.example/2  \n", encoding="utf-8")
    assert ingest.read_web_sources(f) == ["https://a.example/1", "https://b.example/2"]
    assert ingest.read_web_sources(tmp_path / "absent.txt") == []


def test_cli_ingests_local_docs_and_skips_unsafe_links(isolated_store, monkeypatch, capsys):
    (isolated_store.docs_dir / "faq.md").write_text("# FAQ\n\nLe SPF 50 protège des UVB.", encoding="utf-8")
    isolated_store.web_sources.write_text("http://127.0.0.1/interne\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["ingest", str(isolated_store.docs_dir)])
    ingest.main()
    out = capsys.readouterr().out
    assert "1 lien(s) ignoré(s)" in out
    assert vectorstore.list_sources() == ["faq.md"]
    assert any(e["action"] == "guardrail.url_refused" for e in read_log(5))
