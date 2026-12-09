"""Entraînement de Holler de zéro : `python -m docagent.holler.train [--epochs 40]`.

Réévaluer sans réentraîner : `python -m docagent.holler.train --eval-only`.

Écrit dans `models/holler/` : holler.pt (poids), tokenizer.json, config.json, metrics.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from ..config import PROJECT_ROOT
from ..llm import physical_cores
from .data import REFUSAL, augment, make_split, parse_faq
from .infer import MODEL_DIR, Holler, encode_example, similarity
from .model import PAD, HollerConfig, HollerGPT, train_tokenizer


def _rel(path: Path) -> str:
    """Chemin relatif au projet (pas de chemin personnel dans les fichiers publiés)."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def make_batch(examples: list[tuple[str, str]], tok, context: int, rng: random.Random,
               augment_p: float) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for q, a in examples:
        if rng.random() < augment_p:
            q = augment(q, rng)
        seq, n_prompt = encode_example(tok, q, a)
        seq = seq[: context + 1]
        x, y = seq[:-1], seq[1:]
        y = [-100] * (n_prompt - 1) + y[n_prompt - 1:]  # on n'apprend que la réponse
        xs.append(x)
        ys.append(y)
    width = max(len(x) for x in xs)
    X = torch.full((len(xs), width), PAD, dtype=torch.long)
    Y = torch.full((len(xs), width), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        X[i, : len(x)] = torch.tensor(x)
        Y[i, : len(y)] = torch.tensor(y)
    return X, Y


def evaluate(holler: Holler, examples: list[tuple[str, str]]) -> dict:
    """Bonne réponse = texte quasi identique à la réponse attendue (≥ 0,9), ou refus attendu et obtenu."""
    faq_ok = faq_n = ood_ok = ood_n = answered = 0
    seconds: list[float] = []
    failures: list[dict] = []
    for q, expected in examples:
        ans = holler.answer(q)
        seconds.append(ans.seconds)
        if expected == REFUSAL:
            ood_n += 1
            ok = ans.refused
            ood_ok += ok
        else:
            faq_n += 1
            answered += not ans.refused
            ok = not ans.refused and similarity(ans.text, expected) >= 0.9
            faq_ok += ok
        if not ok and len(failures) < 15:
            failures.append({"question": q, "obtenu": ans.text[:120], "confiance": round(ans.confidence, 3)})
    return {
        "faq_accuracy": round(faq_ok / max(faq_n, 1), 3), "faq_n": faq_n,
        "faq_answered": answered, "precision_when_answering": round(faq_ok / max(answered, 1), 3),
        "refusal_accuracy": round(ood_ok / max(ood_n, 1), 3), "refusal_n": ood_n,
        "mean_seconds": round(sum(seconds) / len(seconds), 3), "max_seconds": round(max(seconds), 3),
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Entraîne Holler de zéro sur la FAQ AjiparaAssist.")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--vocab", type=int, default=2000)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--augment", type=float, default=0.5, help="part des questions bruitées à chaque époque")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=MODEL_DIR)
    ap.add_argument("--overlap", type=float, default=0.4,
                    help="garde-fou : ressemblance minimale (trigrammes) avec une formulation apprise")
    ap.add_argument("--eval-only", action="store_true", help="réévaluer le modèle déjà entraîné")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_num_threads(physical_cores())
    rng = random.Random(args.seed)

    entries = parse_faq()
    split = make_split(entries, seed=args.seed)
    if args.eval_only:
        loaded = Holler.load(args.out)
        old = json.loads((args.out / "metrics.json").read_text(encoding="utf-8")) if (args.out / "metrics.json").exists() else {}
        _set_overlap(args.out, args.overlap)
        return report(loaded.model, loaded.tok, entries, split, loaded.threshold, args.overlap, args.out,
                      old.get("loss_history", []))
    # Le tokenizer ne voit que les données d'entraînement (pas les formulations de test).
    tok = train_tokenizer([q for q, _ in split.train] + [e.answer for e in entries] + [REFUSAL], args.vocab)
    longest = max(len(encode_example(tok, q, a)[0]) for q, a in split.train + split.test)
    cfg = HollerConfig(vocab_size=tok.get_vocab_size(), context=max(64, math.ceil(longest / 32) * 32),
                       d_model=args.d_model, n_layers=args.layers, n_heads=args.heads, dropout=args.dropout)
    model = HollerGPT(cfg)
    print(f"Holler : {model.n_params() / 1e6:.2f} M paramètres, vocabulaire {cfg.vocab_size}, contexte {cfg.context}")
    print(f"{len(entries)} questions FAQ · {len(split.train)} exemples d'entraînement · {len(split.test)} de test")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(split.train) / args.batch)
    total = steps_per_epoch * args.epochs
    warmup = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    threshold = 0.6

    def save(epoch: int, seconds: float) -> None:
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.out / "holler.pt")
        tok.save(str(args.out / "tokenizer.json"))
        meta = {"model": cfg.to_dict(), "threshold": threshold, "overlap_threshold": args.overlap,
                "n_params": model.n_params(),
                "training": {k: (_rel(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
                | {"epochs_done": epoch, "seconds": round(seconds), "train_examples": len(split.train)}}
        (args.out / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    t0 = time.time()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        data = split.train[:]
        rng.shuffle(data)
        losses = []
        for i in range(0, len(data), args.batch):
            X, Y = make_batch(data[i: i + args.batch], tok, cfg.context, rng, args.augment)
            _, loss = model(X, Y)
            assert loss is not None
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        mean = sum(losses) / len(losses)
        history.append(round(mean, 4))
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"époque {epoch:4d}/{args.epochs}  perte {mean:.4f}  ({time.time() - t0:.0f} s)", flush=True)
        if epoch % 10 == 0 or epoch == args.epochs:  # point de reprise : rien n'est perdu si le processus s'arrête
            save(epoch, time.time() - t0)


    return report(model, tok, entries, split, threshold, args.overlap, args.out, history)


def _set_overlap(out: Path, overlap: float) -> None:
    cfg_path = out / "config.json"
    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    meta["overlap_threshold"] = overlap
    cfg_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def report(model: HollerGPT, tok, entries, split, threshold: float, overlap: float, out: Path,
           history: list) -> dict:
    """Évalue sans puis avec le garde-fou. Le garde-fou ne connaît que les formulations d'entraînement."""
    known: dict[str, list[str]] = {}
    for q, a in split.train:
        known.setdefault(a, []).append(q)
    sample = random.Random(1).sample(split.train, 100)
    metrics: dict = {}
    for label, ov in (("sans garde-fou", 0.0), (f"avec garde-fou (trigrammes >= {overlap})", overlap)):
        holler = Holler(model, tok, entries, threshold=threshold, overlap_threshold=ov, known=known)
        metrics[f"test, {label}"] = evaluate(holler, split.test)
        metrics[f"train, {label}"] = evaluate(holler, sample)
    metrics["loss_history"] = history
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, m in metrics.items():
        if name == "loss_history":
            continue
        print(f"{name} : FAQ {m['faq_accuracy']:.0%} ({m['faq_n']}), juste quand il répond "
              f"{m['precision_when_answering']:.0%} ({m['faq_answered']} réponses), refus hors sujet "
              f"{m['refusal_accuracy']:.0%} ({m['refusal_n']}), {m['mean_seconds']:.2f} s (max {m['max_seconds']:.2f} s)")
    return metrics


if __name__ == "__main__":
    main()
