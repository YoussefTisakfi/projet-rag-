"""Évaluation du système RAG sur un jeu de questions annotées (eval/questions.json).

Métriques calculées :
- retrieval_hit@k   : au moins une source attendue figure parmi les k passages récupérés
- citation_precision: part des sources citées dans la réponse qui sont des sources attendues
- citation_rate     : la réponse contient au moins une citation (pour les questions dans le corpus)
- keyword_recall    : part des mots-clés attendus présents dans la réponse
- refusal_ok        : pour les questions hors corpus, l'agent refuse au lieu d'inventer

Usage :
    python eval/evaluate.py [--k 5] [--out eval/results/run.json]

Pour le rapport : relancer après avoir changé CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL ou TOP_K
(dans .env, puis réingérer dans une nouvelle collection) et comparer les résultats.
Piste d'amélioration : ajouter RAGAS (faithfulness, answer_relevancy, context_precision).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docagent.config import settings  # noqa: E402
from docagent.llm import active_model_name  # noqa: E402
from docagent.rag import answer_question, is_refusal  # noqa: E402
from docagent.vectorstore import warm_up  # noqa: E402


def evaluate(questions: list[dict], k: int) -> dict:
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        ans = answer_question(q["question"], k=k)
        latency = time.perf_counter() - t0

        expected = set(q.get("expected_sources", []))
        retrieved_sources = {c.source for c in ans.retrieved}
        cited_sources = [c.source for c in ans.citations]
        text = ans.text.lower()
        kws = q.get("expected_keywords", [])

        row = {
            "question": q["question"],
            "answer": ans.text,
            "cited": cited_sources,
            "latency_s": round(latency, 2),
            "keyword_recall": (sum(k.lower() in text for k in kws) / len(kws)) if kws else None,
        }
        if expected:
            row["retrieval_hit"] = bool(expected & retrieved_sources)
            row["citation_rate"] = bool(cited_sources)
            row["explicit_citation_rate"] = bool(cited_sources) and not ans.citations_inferred
            row["citation_precision"] = (
                sum(s in expected for s in cited_sources) / len(cited_sources) if cited_sources else 0.0
            )
        else:
            row["refusal_ok"] = is_refusal(text)
        rows.append(row)
        print(f"- {q['question'][:60]:<60} | {latency:5.1f}s")

    def avg(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(mean(float(v) for v in vals), 3) if vals else None

    summary = {
        "config": {
            "llm": settings.llm_provider,
            "llm_model": active_model_name(),
            "embedding_model": settings.embedding_model,
            "rerank_model": settings.rerank_model or None,
            "hybrid_search": settings.hybrid_search,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "k": k,
        },
        "metrics": {
            f"retrieval_hit@{k}": avg("retrieval_hit"),
            "citation_rate": avg("citation_rate"),
            "explicit_citation_rate": avg("explicit_citation_rate"),
            "citation_precision": avg("citation_precision"),
            "keyword_recall": avg("keyword_recall"),
            "refusal_ok": avg("refusal_ok"),
            "latency_mean_s": avg("latency_s"),
        },
        "rows": rows,
    }
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--questions", default=str(ROOT / "eval" / "questions.json"))
    p.add_argument("--k", type=int, default=settings.top_k)
    p.add_argument("--out", default=str(ROOT / "eval" / "results" / f"run_{int(time.time())}.json"))
    args = p.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    print("Chargement des modèles (exclu des temps mesurés)…")
    warm_up()
    from docagent.llm import warm_up as warm_up_llm

    warm_up_llm()
    result = evaluate(questions, args.k)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nMétriques :")
    for name, val in result["metrics"].items():
        print(f"  {name:<20} {val}")
    print(f"\nDétails : {out}")


if __name__ == "__main__":
    main()
