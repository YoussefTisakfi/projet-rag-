"""Chargement de Holler et génération d'une réponse."""

from __future__ import annotations

import difflib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer

from ..config import PROJECT_ROOT
from .data import FAQ_SOURCE, OUT_OF_SCOPE, REFUSAL, FaqEntry, normalize_question, parse_faq
from .model import A, EOS, Q, HollerConfig, HollerGPT

MODEL_DIR = PROJECT_ROOT / "models" / "holler"
MAX_QUESTION_TOKENS = 48


def encode_prompt(tok: Tokenizer, question: str) -> list[int]:
    return [Q, *tok.encode(normalize_question(question)).ids[:MAX_QUESTION_TOKENS], A]


def encode_example(tok: Tokenizer, question: str, answer: str) -> tuple[list[int], int]:
    """Séquence complète `<q> question <a> réponse <eos>` et longueur du prompt (non pénalisé dans la perte)."""
    prompt = encode_prompt(tok, question)
    return prompt + tok.encode(answer).ids + [EOS], len(prompt)


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _trigrams(text: str) -> set[str]:
    text = f" {text} "
    return {text[i:i + 3] for i in range(len(text) - 2)}


def question_overlap(question: str, formulations: list[str]) -> float:
    """Part des trigrammes de la question présents dans la formulation apprise la plus proche (0 à 1)."""
    g = _trigrams(normalize_question(question))
    return max((len(g & _trigrams(f)) / max(len(g), 1) for f in formulations), default=0.0)


def known_formulations(entries: list[FaqEntry]) -> dict[str, list[str]]:
    """Réponse → formulations apprises (normalisées), y compris les questions hors sujet."""
    known = {e.answer: [normalize_question(f) for f in e.formulations] for e in entries}
    known[REFUSAL] = [normalize_question(q) for q in OUT_OF_SCOPE]
    return known


@dataclass
class HollerAnswer:
    text: str
    source: str | None      # question de la FAQ dont la réponse a été restituée
    confidence: float       # probabilité moyenne des tokens générés
    seconds: float
    refused: bool
    reason: str = ""        # pourquoi Holler a refusé (question non apprise, confiance, trop éloignée)

    @property
    def citation(self) -> str | None:
        return f"{FAQ_SOURCE} · « {self.source} »" if self.source else None


class Holler:
    def __init__(self, model: HollerGPT, tok: Tokenizer, entries: list[FaqEntry], threshold: float = 0.6,
                 overlap_threshold: float = 0.0, known: dict[str, list[str]] | None = None):
        self.model = model.eval()
        self.tok = tok
        self.entries = entries
        self.threshold = threshold
        # Garde-fou : la question doit ressembler (trigrammes) à une formulation apprise pour la réponse produite.
        self.overlap_threshold = overlap_threshold
        self.known = known if known is not None else known_formulations(entries)
        self.questions = {e.answer: e.question for e in entries}  # réponse → question de la FAQ (citation)

    @classmethod
    def load(cls, directory: Path = MODEL_DIR) -> Holler:
        meta = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        cfg = HollerConfig(**meta["model"])
        model = HollerGPT(cfg)
        model.load_state_dict(torch.load(directory / "holler.pt", map_location="cpu", weights_only=True))
        tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
        return cls(model, tok, parse_faq(), threshold=meta.get("threshold", 0.6),
                   overlap_threshold=meta.get("overlap_threshold", 0.0))

    @staticmethod
    def available(directory: Path = MODEL_DIR) -> bool:
        return all((directory / f).exists() for f in ("config.json", "holler.pt", "tokenizer.json"))

    def match_answer(self, text: str) -> tuple[str | None, float]:
        """Réponse apprise la plus proche du texte généré (cas courant : identique, recherche en O(1))."""
        if text in self.known and text != REFUSAL:
            return text, 1.0
        g = _trigrams(text)  # sinon : ressemblance de Jaccard sur les trigrammes, rapide
        best, score = None, 0.0
        for known_answer in self.known:
            if known_answer == REFUSAL:
                continue
            k = _trigrams(known_answer)
            s = len(g & k) / max(len(g | k), 1)
            if s > score:
                best, score = known_answer, s
        return best, score

    def answer(self, question: str) -> HollerAnswer:
        t0 = time.perf_counter()
        prompt = encode_prompt(self.tok, question)
        ids, confidence = self.model.generate(prompt, max_new_tokens=self.model.cfg.context - len(prompt))
        text = self.tok.decode(ids).strip()
        source, reason = None, ""
        if similarity(text, REFUSAL) >= 0.8:
            reason = "question hors du domaine appris"
        elif confidence < self.threshold:
            reason = f"confiance trop faible ({confidence:.0%})"
        else:
            matched, score = self.match_answer(text)
            if matched is None or score < 0.6:
                reason = "réponse générée incohérente"
            elif question_overlap(question, self.known[matched]) < self.overlap_threshold:
                reason = "question trop éloignée des formulations apprises"
            else:
                source = self.questions.get(matched, self.known[matched][0])
        refused = bool(reason)
        return HollerAnswer(REFUSAL if refused else text, source, confidence, time.perf_counter() - t0, refused, reason)
