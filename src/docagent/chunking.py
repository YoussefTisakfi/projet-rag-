"""Découpage des documents en passages (chunks).

Stratégie par défaut : découpage récursif (paragraphes → phrases → mots) avec chevauchement,
pour garder des passages cohérents sans couper les idées en plein milieu.
Chaque passage reçoit un identifiant stable (hash) : réingérer le même fichier ne crée pas de doublons.

Piste d'expérimentation pour le rapport : comparer plusieurs CHUNK_SIZE / CHUNK_OVERLAP
et mesurer l'impact sur l'évaluation (eval/evaluate.py).
"""

from __future__ import annotations

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]


def chunk_id(doc: Document) -> str:
    key = f"{doc.metadata.get('source')}|{doc.metadata.get('page')}|{doc.metadata.get('chunk_index')}|{doc.page_content}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def split_documents(docs: list[Document], chunk_size: int = 800, chunk_overlap: int = 120) -> list[Document]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap doit être inférieur à chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)

    # Numérotation des passages par (source, page) et identifiant stable
    counters: dict[tuple, int] = {}
    for c in chunks:
        k = (c.metadata.get("source"), c.metadata.get("page"))
        counters[k] = counters.get(k, 0) + 1
        c.metadata["chunk_index"] = counters[k]
        c.metadata["chunk_id"] = chunk_id(c)
    return chunks
