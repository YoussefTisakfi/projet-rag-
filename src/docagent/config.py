"""Configuration centralisée, lue depuis les variables d'environnement / le fichier .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _path(name: str, default: str) -> Path:
    p = Path(os.getenv(name, default))
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama").lower()
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    # Modèle de secours si le principal ne tient pas en mémoire (vide = pas de repli)
    ollama_fallback_model: str = os.getenv("OLLAMA_FALLBACK_MODEL", "llama3.2")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "3072"))
    ollama_num_thread: int = int(os.getenv("OLLAMA_NUM_THREAD", "0"))  # 0 = nb de cœurs physiques
    max_answer_tokens: int = int(os.getenv("MAX_ANSWER_TOKENS", "350"))

    embedding_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    top_k: int = int(os.getenv("TOP_K", "4"))  # passages envoyés au LLM
    # Re-ranking : on récupère FETCH_K candidats par similarité vectorielle, un cross-encoder les reclasse,
    # et on garde les TOP_K meilleurs. RERANK_MODEL vide = désactivé.
    fetch_k: int = int(os.getenv("FETCH_K", "12"))
    rerank_model: str = os.getenv("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    # Recherche hybride : ajoute des candidats BM25 (mots-clés exacts) aux candidats vectoriels, fusion RRF
    hybrid_search: bool = os.getenv("HYBRID_SEARCH", "1").strip().lower() in {"1", "true", "oui", "yes"}

    # Corpus AjiparaAssist par défaut (scripts/build_corpus_ajipara.py). Corpus de cours : DOCS_DIR=data/docs
    docs_dir: Path = _path("DOCS_DIR", "data/ajipara")
    chroma_dir: Path = _path("CHROMA_DIR", "data/chroma")
    web_sources: Path = _path("WEB_SOURCES", "data/sources_web.txt")  # liens web indexés avec le corpus
    # Longueur max gardée par page web (≈ 11 passages) : garde l'indexation de dizaines d'articles raisonnable sur CPU
    web_max_chars: int = int(os.getenv("WEB_MAX_CHARS", "8000"))
    questions_file: Path = _path("QUESTIONS_FILE", "data/questions.json")  # banque de questions de l'interface
    collection_name: str = os.getenv("COLLECTION_NAME", "ajipara")


settings = Settings()
