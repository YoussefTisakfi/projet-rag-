"""Fabrique du LLM : Ollama (local) ou Claude (API Anthropic), selon LLM_PROVIDER.

Réglages Ollama importants sur un portable sans GPU :
- num_ctx      : fenêtre de contexte. 3072 suffit pour 4 passages + question, et consomme moins de RAM que 8192.
- num_predict  : longueur max de la réponse. Sur CPU, chaque token généré coûte ~0,1–0,3 s.
- num_thread   : nombre de cœurs PHYSIQUES (l'hyperthreading ralentit souvent llama.cpp).
- keep_alive   : garde le modèle en mémoire entre deux questions (évite ~10 s de rechargement).
"""

from __future__ import annotations

import os
from functools import lru_cache

from .config import settings


def physical_cores() -> int:
    try:
        import psutil

        return psutil.cpu_count(logical=False) or 4
    except Exception:
        return max(1, (os.cpu_count() or 8) // 2)


_fallback_active = False  # passe à True si le modèle principal n'a pas pu être chargé


def active_model_name() -> str:
    """Nom du modèle réellement utilisé (tient compte du repli éventuel)."""
    if settings.llm_provider == "anthropic":
        return settings.anthropic_model
    return settings.ollama_fallback_model if _fallback_active else settings.ollama_model


@lru_cache(maxsize=2)
def get_llm(temperature: float = 0.1):
    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(  # type: ignore[call-arg]  # champs pydantic à alias, mal vus par mypy
            model=settings.anthropic_model, temperature=temperature, max_tokens=settings.max_answer_tokens
        )
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=active_model_name(),
            base_url=settings.ollama_base_url,
            temperature=temperature,
            num_ctx=settings.ollama_num_ctx,
            num_predict=settings.max_answer_tokens,
            num_thread=settings.ollama_num_thread or physical_cores(),
            keep_alive="30m",
        )
    raise ValueError(f"LLM_PROVIDER inconnu : {settings.llm_provider!r} (attendu : ollama | anthropic)")


def warm_up() -> str | None:
    """Charge le modèle en mémoire à l'avance (à appeler au démarrage de l'interface).

    Si le modèle principal ne se charge pas (typiquement : RAM insuffisante pour qwen2.5:7b), on bascule
    sur OLLAMA_FALLBACK_MODEL plutôt que de laisser l'interface sans réponse. Retourne alors un message
    expliquant le repli, sinon None."""
    global _fallback_active
    try:
        get_llm().invoke("Réponds simplement : OK")
        return None
    except Exception as exc:
        fallback = settings.ollama_fallback_model
        if settings.llm_provider != "ollama" or _fallback_active or not fallback or fallback == settings.ollama_model:
            raise
        _fallback_active = True
        get_llm.cache_clear()
        get_llm().invoke("Réponds simplement : OK")
        reason = "mémoire insuffisante" if "alloc" in str(exc).lower() else type(exc).__name__
        return (f"Le modèle {settings.ollama_model} n'a pas pu être chargé ({reason}) : "
                f"repli sur {fallback}. Fermez des applications puis redémarrez pour utiliser {settings.ollama_model}.")
