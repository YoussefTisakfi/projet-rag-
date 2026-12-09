"""Banque de questions (data/questions.json) : suggestions de l'accueil, recherche et « questions similaires ».

La similarité réutilise le BM25 de la recherche hybride : une question tapée librement retrouve les questions
de la banque qui partagent ses mots-clés (accents et mots vides ignorés).
"""

from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path

from .config import settings
from .hybrid import tokenize


@lru_cache(maxsize=4)
def load_bank(path: str | None = None) -> dict[str, list[str]]:
    p = Path(path) if path else settings.questions_file
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {theme: [q for q in qs if isinstance(q, str) and q.strip()]
            for theme, qs in data.items() if not theme.startswith("_") and isinstance(qs, list)}


def all_questions(bank: dict[str, list[str]] | None = None) -> list[tuple[str, str]]:
    bank = load_bank() if bank is None else bank
    return [(theme, q) for theme, qs in bank.items() for q in qs]


@lru_cache(maxsize=4)
def _index(items: tuple[tuple[str, str], ...]):
    from rank_bm25 import BM25Okapi

    return BM25Okapi([tokenize(q) or ["_"] for _, q in items])


def similar(text: str, k: int = 4, exclude: set[str] | None = None,
            bank: dict[str, list[str]] | None = None) -> list[tuple[str, str]]:
    """Les k questions de la banque les plus proches de `text` (thème, question)."""
    items = tuple(all_questions(bank))
    exclude = {e.strip().lower() for e in (exclude or set())}
    tokens = tokenize(text)
    if not items or not tokens:
        return []
    scores = _index(items).get_scores(tokens)
    ranked = sorted(zip(items, scores), key=lambda x: x[1], reverse=True)
    return [it for it, s in ranked if s > 0 and it[1].strip().lower() not in exclude][:k]


def random_question(bank: dict[str, list[str]] | None = None, rng: random.Random | None = None) -> tuple[str, str] | None:
    items = [it for it in all_questions(bank) if not it[0].lower().startswith("hors corpus")]
    return (rng or random).choice(items) if items else None
