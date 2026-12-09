"""Holler : petit modèle de langage entraîné de zéro sur la FAQ AjiparaAssist.

Aucun poids pré-entraîné : le tokenizer (BPE) et le transformer sont appris uniquement sur
`data/ajipara/faq_conseils_dermo.md` (117 questions, ~1 000 formulations FR / EN / darija).

- `python -m docagent.holler.train` : entraîne le modèle et écrit `models/holler/`
- `Holler.load().answer("question")` : réponse en ~1 s sur CPU
"""

from .infer import Holler, HollerAnswer

__all__ = ["Holler", "HollerAnswer"]
