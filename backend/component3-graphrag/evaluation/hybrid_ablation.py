"""Ablation: what dense embeddings add to GraphRAG, on every question set.

    python -m vector_store.index             # once, for the model in C3_EMBEDDING_MODEL
    python -m evaluation.hybrid_ablation     # -> data/evaluation/hybrid_ablation.csv

GraphRAG is run with the same graph and date filter and different text matching:
- text only: TF-IDF word coverage (no embeddings);
- hybrid w: (1 - w) x word coverage + w x closeness in meaning (dense cosine);
- + meaning gate c: a relief or provision rule may also be chosen when the question is at least
  c close (cosine) to the rule's own words, without naming it.
Flat RAG (BM25 and dense, no graph, no dates) is shown for reference. The default in
retrieval_api.graph_backend is the variant that keeps every refusal and the most answers.
"""

from __future__ import annotations

import csv
import sys

from c3_common.config import COMPONENT_DIR
from evaluation.retrieval import (
    _load_data,
    gold_versions,
    load_questions,
    run_flat,
    run_graphrag,
    summarise,
)
from retrieval_api import graph_backend

SETS = {"dev": "retrieval_questions.csv", "stress": "stress_questions.csv",
        "paraphrase": "paraphrase_questions.csv"}  # fmt: skip
VARIANTS = [  # (name, dense weight, meaning gate cosine)
    ("GraphRAG, text only", 0.0, None),
    ("GraphRAG, hybrid 0.25", 0.25, None),
    ("GraphRAG, hybrid 0.5", 0.5, None),
    ("GraphRAG, text + gate 0.75", 0.0, 0.75),
    ("GraphRAG, text + gate 0.80", 0.0, 0.80),
    ("GraphRAG, hybrid 0.25 + gate 0.75", 0.25, 0.75),
]


def _pct(x):
    return "  n/a" if x is None else f"{x * 100:5.1f}"


def main() -> int:
    chunks, data = _load_data("files")
    if not data.vectors:
        print("No vector index. Run: python -m vector_store.index")
        return 1
    gt = COMPONENT_DIR / "ground_truth"
    golds_by_rule = {}
    for g in gold_versions(gt):
        golds_by_rule.setdefault(g.rule_key, []).append(g)
    saved = graph_backend.DENSE_WEIGHT, graph_backend.MEANING_COSINE
    rows = []
    try:
        for set_name, file in SETS.items():
            questions = load_questions(gt, gt / file)
            runs = [("Flat RAG (BM25)", run_flat(questions, chunks, golds_by_rule)),
                    ("Flat RAG (dense)", run_flat(questions, chunks, golds_by_rule,
                                                  data.vectors, "flat_rag_dense"))]  # fmt: skip
            for name, weight, gate in VARIANTS:
                graph_backend.DENSE_WEIGHT, graph_backend.MEANING_COSINE = weight, gate
                runs.append((name, run_graphrag(questions, chunks, golds_by_rule, data)))
            for name, outs in runs:
                s = summarise(questions, outs)
                rows.append({
                    "set": set_name, "system": name,
                    "answerable": s["answerable_questions"],
                    "out_of_scope": s["out_of_scope_questions"],
                    "evidence_at_1": s["correct_evidence_at_1"],
                    "correct_answer": s.get("correct_answer"),
                    "refused_out_of_scope": s["refused_out_of_scope"],
                    "outdated_at_1": s["outdated_law_at_1"],
                    "wrong_answers": " ".join(s.get("wrong_answers", [])),
                    "answered_out_of_scope": " ".join(s.get("answered_out_of_scope", [])),
                })  # fmt: skip
    finally:
        graph_backend.DENSE_WEIGHT, graph_backend.MEANING_COSINE = saved

    print(f"model: {data.vectors.model}\n")
    head = f"{'set':11}{'system':36}{'evid@1':>7}{'answer':>8}{'refused':>8}{'outdated':>9}"
    print(head + "\n" + "-" * len(head))
    for r in rows:
        print(f"{r['set']:11}{r['system']:36}{_pct(r['evidence_at_1']):>7}"
              f"{_pct(r['correct_answer']):>8}{_pct(r['refused_out_of_scope']):>8}"
              f"{_pct(r['outdated_at_1']):>9}")  # fmt: skip
    out = COMPONENT_DIR / "data" / "evaluation" / "hybrid_ablation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWritten to {out} (with the wrong answers and wrongly answered questions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
