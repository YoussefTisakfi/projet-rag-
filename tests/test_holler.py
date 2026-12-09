"""Tests de Holler (modèle entraîné de zéro) : données, tokenizer, apprentissage, sauvegarde et refus."""

from __future__ import annotations

import json
import random

import torch

from docagent.holler.data import REFUSAL, augment, make_split, normalize_question, parse_faq
from docagent.holler.infer import Holler
from docagent.holler.model import EOS, HollerConfig, HollerGPT, train_tokenizer
from docagent.holler.train import make_batch


def test_parse_faq_reads_117_entries_without_url_paragraph():
    entries = parse_faq()
    assert len(entries) == 117
    assert all(e.answer and e.question.endswith("?") for e in entries)
    assert sum(len(e.variants) for e in entries) > 700
    assert not any("http" in e.answer for e in entries)  # « Sources des questions » exclu


def test_normalize_and_augment():
    assert normalize_question("  Quel SPF choisir, l'été ?! ") == "quel spf choisir l'ete"
    rng = random.Random(0)
    noisy = {augment("comment connaitre mon type de peau", rng) for _ in range(30)}
    assert len(noisy) > 5  # bruit varié


def test_split_keeps_test_formulations_out_of_training():
    split = make_split(parse_faq())
    train_q = {q for q, _ in split.train}
    assert not train_q & {q for q, _ in split.test}
    assert any(a == REFUSAL for _, a in split.test) and any(a == REFUSAL for _, a in split.train)


def _tiny_holler(pairs: list[tuple[str, str]], steps: int = 250) -> Holler:
    torch.manual_seed(0)
    tok = train_tokenizer([q for q, _ in pairs] + [a for _, a in pairs], vocab_size=300)
    model = HollerGPT(HollerConfig(vocab_size=tok.get_vocab_size(), context=96, d_model=64, n_layers=2,
                                   n_heads=2, dropout=0.0))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    rng = random.Random(0)
    for _ in range(steps):
        X, Y = make_batch(pairs, tok, 96, rng, augment_p=0.0)
        _, loss = model(X, Y)
        assert loss is not None
        opt.zero_grad()
        loss.backward()
        opt.step()
    known = {a: [normalize_question(q)] for q, a in pairs}
    return Holler(model, tok, parse_faq(), threshold=0.5, overlap_threshold=0.4, known=known)


PAIRS = [
    ("quel spf choisir", "Un SPF 50 pour le visage chaque jour."),
    ("retinol grossesse", "Le rétinol est déconseillé pendant la grossesse."),
    ("qui a gagne la coupe du monde", REFUSAL),
]


def test_holler_learns_answers_and_refusal_from_scratch(tmp_path):
    holler = _tiny_holler(PAIRS)
    assert holler.answer("Quel SPF choisir ?").text == PAIRS[0][1]
    assert holler.answer("rétinol grossesse").text == PAIRS[1][1]
    off = holler.answer("Qui a gagné la Coupe du monde ?")
    assert off.refused and off.text == REFUSAL and off.source is None

    # sauvegarde puis rechargement : même réponse
    torch.save(holler.model.state_dict(), tmp_path / "holler.pt")
    holler.tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text(json.dumps({"model": holler.model.cfg.to_dict(), "threshold": 0.5}))
    assert Holler.available(tmp_path)
    reloaded = Holler.load(tmp_path)
    reloaded.known = holler.known  # réponses factices du test (absentes de la FAQ)
    assert reloaded.answer("quel spf choisir").text == PAIRS[0][1]


def test_low_confidence_becomes_refusal():
    torch.manual_seed(0)
    tok = train_tokenizer(["a b c"], vocab_size=280)
    untrained = HollerGPT(HollerConfig(vocab_size=tok.get_vocab_size(), context=32, d_model=32, n_layers=1, n_heads=2))
    ans = Holler(untrained, tok, parse_faq(), threshold=0.5).answer("n'importe quoi")
    assert ans.refused and ans.text == REFUSAL and ans.confidence < 0.5


def test_generate_stops_at_eos():
    cfg = HollerConfig(vocab_size=10, context=16, d_model=16, n_layers=1, n_heads=2)
    model = HollerGPT(cfg)
    with torch.no_grad():  # force le modèle à toujours prédire <eos>
        model.head.weight.zero_()
        model.ln_f.bias.zero_()
        model.ln_f.weight.zero_()
        model.head.weight[EOS].fill_(1.0)
        model.ln_f.bias.fill_(1.0)
    out, conf = model.generate([1, 2], max_new_tokens=10)
    assert out == [] and conf > 0
