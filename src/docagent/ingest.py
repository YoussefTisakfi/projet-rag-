"""Pipeline d'ingestion : chargement → découpage → vectorisation → stockage.

Usage :
    python -m docagent.ingest                    # ingère data/docs/
    python -m docagent.ingest chemin/vers/dossier
    python -m docagent.ingest --url https://exemple.com/article
    python -m docagent.ingest --no-web           # sans les liens de data/sources_web.txt

Les URL listées dans data/sources_web.txt (WEB_SOURCES) sont indexées à chaque lancement ; une page déjà
indexée n'est pas re-vectorisée (identifiants de passages stables), une page inaccessible est ignorée.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .chunking import split_documents
from .audit import log_action
from .config import settings
from .guardrails import check_url
from .loaders import load_directory, load_file, load_url
from .vectorstore import add_chunks


def ingest_documents(docs) -> tuple[int, int]:
    chunks = split_documents(docs, settings.chunk_size, settings.chunk_overlap)
    added = add_chunks(chunks)
    return len(chunks), added


def ingest_path(path: Path, actor: str = "system") -> tuple[int, int]:
    docs = load_directory(path) if path.is_dir() else load_file(path)
    total, added = ingest_documents(docs)
    log_action("ingest.path", actor=actor, path=str(path), passages=total, added=added)
    return total, added


def _truncate(text: str, limit: int) -> str:
    """Coupe un long article à `limit` caractères, à la fin d'un paragraphe (introduction + premières sections)."""
    if limit <= 0 or len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit)
    return text[: cut if cut > limit // 2 else limit]


def ingest_url(url: str, actor: str = "system") -> tuple[int, int]:
    """Télécharge et indexe une page. Garde-fou : check_url refuse les adresses locales ou privées (SSRF)."""
    try:
        url = check_url(url)
    except ValueError as exc:
        log_action("guardrail.url_refused", actor=actor, url=url, reason=str(exc))
        raise
    docs = load_url(url)
    for d in docs:
        d.page_content = _truncate(d.page_content, settings.web_max_chars)
    total, added = ingest_documents(docs)
    log_action("ingest.url", actor=actor, url=url, passages=total, added=added)
    return total, added


def read_web_sources(path: Path | None = None) -> list[str]:
    path = path or settings.web_sources
    if not path.exists():
        return []
    lines = (ln.strip() for ln in path.read_text(encoding="utf-8").splitlines())
    return [ln for ln in lines if ln and not ln.startswith("#")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingestion de documents dans la base vectorielle")
    parser.add_argument("path", nargs="?", default=str(settings.docs_dir), help="Fichier ou dossier à ingérer")
    parser.add_argument("--url", action="append", default=[], help="URL d'article à ingérer (répétable)")
    parser.add_argument("--no-web", action="store_true", help="Ne pas indexer les liens de data/sources_web.txt")
    args = parser.parse_args()

    total, added = ingest_path(Path(args.path))
    print(f"Documents locaux : {total} passages, {added} nouveaux.")
    urls = list(dict.fromkeys(args.url + ([] if args.no_web else read_web_sources())))
    failed = []
    for i, url in enumerate(urls, start=1):
        try:
            t, a = ingest_url(url)
            total, added = total + t, added + a
            print(f"  [{i}/{len(urls)}] {url} : {t} passages ({a} nouveaux)")
        except Exception as exc:  # une page inaccessible ne bloque pas les autres
            failed.append(url)
            print(f"  [{i}/{len(urls)}] {url} : ignorée ({type(exc).__name__}: {exc})")
    print(f"{total} passages traités, {added} nouveaux ajoutés dans '{settings.collection_name}'."
          + (f" {len(failed)} lien(s) ignoré(s)." if failed else ""))


if __name__ == "__main__":
    main()
