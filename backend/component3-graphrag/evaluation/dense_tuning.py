"""How close in meaning each test question is to each rule, with the real embedding model.

    python -m vector_store.index          # once: embed the chunks
    python -m evaluation.dense_tuning     # writes data/evaluation/dense_tuning.csv

For every question of the dev, stress and paraphrase sets: the cosine similarity of the question
with the expected rule's own words (title and each version's text), with the closest OTHER rule,
and with the expected rule's evidence chunks. The thresholds in retrieval_api.graph_backend
(COSINE_FLOOR, COSINE_CEILING, STRONG_MEANING) are set from these numbers: a strong-meaning
cosine above every out-of-scope question's best and below most answerable questions' own rule.
"""

from __future__ import annotations

import csv
import sys
from statistics import median

from c3_common.config import COMPONENT_DIR
from evaluation.retrieval import _load_data, load_questions, provision_chunks
from retrieval_api.graph_backend import _rule_texts

SETS = ("retrieval_questions.csv", "stress_questions.csv", "paraphrase_questions.csv")


def main() -> int:
    chunks, data = _load_data("files")
    if not data.vectors:
        print("No vector index. Run: python -m vector_store.index")
        return 1
    gt = COMPONENT_DIR / "ground_truth"
    keys = sorted({v["rule_key"] for v in data.versions})
    rows = []
    for name in SETS:
        if not (gt / name).exists():
            continue
        for q in load_questions(gt, gt / name):
            per_rule = {k: max(data.vectors.text_similarity(q.text, _rule_texts(k, data)))
                        for k in keys}  # fmt: skip
            expected = q.gold.rule_key if q.gold else "none"
            others = {k: c for k, c in per_rule.items() if k != expected}
            other_key = max(others, key=others.get)
            dense = data.vectors.similarity(q.text)
            right = provision_chunks(q.gold, chunks) if q.gold else set()
            rows.append({
                "set": name.split("_")[0], "qid": q.qid, "expected": expected,
                "cos_expected_rule": round(per_rule[expected], 4) if q.gold else "",
                "best_other_rule": other_key, "cos_best_other_rule": round(others[other_key], 4),
                "cos_best_gold_chunk": round(max((dense.get(c, 0.0) for c in right),
                                                 default=0.0), 4) if right else "",
                "cos_best_any_chunk": round(max(dense.values()), 4),
                "question": q.text,
            })  # fmt: skip
    out = COMPONENT_DIR / "data" / "evaluation" / "dense_tuning.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def stats(xs):
        xs = sorted(xs)
        return f"min {xs[0]:.3f}  median {median(xs):.3f}  max {xs[-1]:.3f}" if xs else "-"

    pos = [r for r in rows if r["expected"] != "none"]
    neg = [r for r in rows if r["expected"] == "none"]
    print(f"model: {data.vectors.model}  ({len(pos)} answerable, {len(neg)} out-of-scope)")
    print("answerable, own rule:          ", stats([r["cos_expected_rule"] for r in pos]))
    print("answerable, closest other rule:", stats([r["cos_best_other_rule"] for r in pos]))
    print("out-of-scope, closest rule:    ", stats([r["cos_best_other_rule"] for r in neg]))
    gold_chunk = [r["cos_best_gold_chunk"] for r in pos if r["cos_best_gold_chunk"] != ""]
    print("answerable, own evidence chunk:", stats(gold_chunk))
    print("out-of-scope, closest chunk:   ", stats([r["cos_best_any_chunk"] for r in neg]))
    print(f"\nWritten to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
