"""Chargement de documents hétérogènes : PDF, Markdown/TXT, HTML local et URL web.

Chaque document produit est un `Document` LangChain dont les métadonnées contiennent
au minimum `source` (nom de fichier ou URL) et, pour les PDF, `page` (numérotée à partir de 1).
Ces métadonnées servent ensuite à citer précisément les sources.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".pptx", ".md", ".txt", ".html", ".htm"}

# Les PDF produits par LaTeX (beamer) donnent souvent des accents décomposés : "mod`eles", "D´eveloppement",
# "coˆut", "fran¸cais". On recompose ces caractères, sinon embeddings et recherche se dégradent.
_SPACING_ACCENTS = {"`": "̀", "´": "́", "ˆ": "̂", "¨": "̈", "˜": "̃"}
_ACCENT_BEFORE = re.compile(r"([`´ˆ¨˜])\s?([A-Za-zı])")
_CEDILLA_AFTER = re.compile(r"([cC])\s?¸")
_CEDILLA_BEFORE = re.compile(r"¸\s?([cC])")


def clean_text(text: str) -> str:
    text = _ACCENT_BEFORE.sub(lambda m: ("i" if m.group(2) == "ı" else m.group(2)) + _SPACING_ACCENTS[m.group(1)], text)
    text = _CEDILLA_BEFORE.sub(lambda m: m.group(1) + "̧", text)
    text = _CEDILLA_AFTER.sub(lambda m: m.group(1) + "̧", text)
    text = unicodedata.normalize("NFKC", text)  # recompose é, è… et éclate les ligatures (ﬁ → fi)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(path: Path) -> list[Document]:
    import pymupdf

    docs: list[Document] = []
    with pymupdf.open(path) as pdf:
        title = (pdf.metadata or {}).get("title") or path.stem
        for i, page in enumerate(pdf, start=1):
            text = clean_text(page.get_text("text"))
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": path.name, "page": i, "title": title, "type": "pdf"},
                    )
                )
    return docs


def load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    return [Document(page_content=text, metadata={"source": path.name, "title": path.stem, "type": path.suffix[1:]})]


def load_html_file(path: Path) -> list[Document]:
    import trafilatura

    html = path.read_text(encoding="utf-8", errors="ignore")
    text = trafilatura.extract(html, include_comments=False) or ""
    if not text.strip():
        return []
    return [Document(page_content=text, metadata={"source": path.name, "title": path.stem, "type": "html"})]


def load_url(url: str) -> list[Document]:
    """Télécharge un article web et en extrait le texte principal."""
    import trafilatura

    downloaded = trafilatura.fetch_url(url)
    if not downloaded:  # certains sites (Wikipédia…) exigent un User-Agent explicite
        import urllib.request

        req = urllib.request.Request(url, headers={"User-Agent": "AjiparaAssist/1.0 (projet etudiant EMSI; RAG)"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                downloaded = resp.read().decode("utf-8", errors="ignore")
        except Exception:
            downloaded = None
    if not downloaded:
        raise ValueError(f"Impossible de télécharger {url}")
    text = trafilatura.extract(downloaded, include_comments=False) or ""
    meta = trafilatura.extract_metadata(downloaded)
    title = (meta.title if meta and meta.title else url)
    if not text.strip():
        return []
    return [Document(page_content=text, metadata={"source": url, "title": title, "type": "web"})]


def load_pptx(path: Path) -> list[Document]:
    """Une diapositive = un document (métadonnée `page` = numéro de diapo, pour la citation)."""
    from pptx import Presentation

    docs: list[Document] = []
    for i, slide in enumerate(Presentation(str(path)).slides, start=1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                parts.append(shape.text_frame.text)
            elif getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    parts.append(" | ".join(c.text for c in row.cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            parts.append(slide.notes_slide.notes_text_frame.text)
        text = "\n".join(p.strip() for p in parts if p.strip())
        if text:
            docs.append(Document(page_content=text, metadata={"source": path.name, "page": i, "title": path.stem, "type": "pptx"}))
    return docs


def load_file(path: Path) -> list[Document]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext == ".pptx":
        return load_pptx(path)
    if ext in {".md", ".txt"}:
        return load_text(path)
    if ext in {".html", ".htm"}:
        return load_html_file(path)
    raise ValueError(f"Format non supporté : {path.name}")


def iter_files(directory: Path) -> Iterable[Path]:
    for p in sorted(directory.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield p


def load_directory(directory: Path) -> list[Document]:
    docs: list[Document] = []
    for path in iter_files(directory):
        try:
            docs.extend(load_file(path))
        except Exception as exc:  # un fichier corrompu ne doit pas bloquer toute l'ingestion
            print(f"[warn] {path.name} ignoré : {exc}")
    return docs
