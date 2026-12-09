"""Fixtures partagées.

`isolated_store` : base Chroma temporaire + embeddings factices déterministes + journal temporaire.
Les tests d'intégration tournent ainsi sans télécharger de modèle, sans Ollama et sans réseau (CI).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage

import docagent.config as config
import docagent.ingest as ingest
import docagent.llm as llm
import docagent.rag as rag
import docagent.vectorstore as vectorstore


@pytest.fixture
def isolated_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_settings = dataclasses.replace(
        config.settings,
        chroma_dir=tmp_path / "chroma",
        docs_dir=tmp_path / "docs",
        web_sources=tmp_path / "sources_web.txt",
        collection_name="tests",
        rerank_model="",  # pas de cross-encoder à télécharger
        hybrid_search=True,
        llm_provider="ollama",
        ollama_model="qwen2.5:7b",  # indépendant du .env local (absent en CI)
        ollama_fallback_model="llama3.2",
    )
    for module in (config, vectorstore, ingest, rag, llm):
        monkeypatch.setattr(module, "settings", test_settings)
    monkeypatch.setattr(vectorstore, "get_embeddings", lambda model_name=None: DeterministicFakeEmbedding(size=64))
    monkeypatch.setenv("AUDIT_LOG", str(tmp_path / "logs" / "actions.jsonl"))
    vectorstore.get_vectorstore.cache_clear()
    vectorstore.reset_bm25()
    test_settings.docs_dir.mkdir(parents=True)
    yield test_settings
    vectorstore.get_vectorstore.cache_clear()
    vectorstore.reset_bm25()


class FakeLLM:
    """LLM factice : renvoie une réponse fixée et garde les prompts reçus."""

    def __init__(self, answer: str):
        self.answer = answer
        self.prompts: list[str] = []

    def invoke(self, prompt):
        self.prompts.append(prompt if isinstance(prompt, str) else str(prompt))
        return AIMessage(content=self.answer)

    def stream(self, prompt):
        self.prompts.append(prompt)
        for word in self.answer.split(" "):
            yield AIMessage(content=word + " ")


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch):
    def make(answer: str) -> FakeLLM:
        fake = FakeLLM(answer)
        monkeypatch.setattr(rag, "get_llm", lambda temperature=0.1: fake)
        return fake

    return make
