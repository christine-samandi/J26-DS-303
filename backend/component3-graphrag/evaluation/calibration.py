"""Confidence calibration: does C3's confidence score match how often it is right?

    python -m evaluation.calibration                 # dev + stress + paraphrase sets
    python -m evaluation.calibration --source neo4j  # against the live graph

Every result GraphRAG returns (up to top_k per question, not only the first) is labelled
against the ground truth: correct when it is the expected rule, in force on the question's date,
with the expected version's dates. Any result for an out-of-scope question is wrong. Then:
- reliability table: results grouped by confidence (bins of 0.1): mean confidence vs share correct;
- ECE (expected calibration error): the average gap between the two, weighted by bin size
  (0 = perfectly calibrated);
- Brier score: mean squared error of the confidence as a probability of being correct;
- per level (high / medium / low): how often each is right, i.e. what a Pass / Regenerate /
  Human-Review decision on that level would get;
- a reliability diagram (calibration.png) when matplotlib is installed.
Proposal 3.4: "Calibration curve against ground-truth correctness".
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from c3_common.config import COMPONENT_DIR
from evaluation.retrieval import _load_data, load_questions
from j26_contracts.retrieval import RetrievalRequest

SETS = ("retrieval_questions.csv", "stress_questions.csv", "paraphrase_questions.csv")
BINS = [i / 10 for i in range(11)]
DECISION = {"high": "Pass", "medium": "Regenerate", "low": "Human review"}


def label_results(questions, data, top_k: int = 5) -> list[dict]:
    from retrieval_api.graph_backend import retrieve

    rows = []
    for q in questions:
        req = RetrievalRequest(schema_version="1.0.0", request_id=q.qid, query_text=q.text,
                               as_of_date=q.day, top_k=top_k, caller="evaluation")  # fmt: skip
        for rank, r in enumerate(retrieve(req, data).results, 1):
            correct = bool(
                q.gold
                and r.rule_key == q.rule_key
                and r.validity.in_force_on_as_of_date
                and r.validity.valid_from == q.gold.valid_from
                and r.validity.valid_to == q.gold.valid_to
            )
            rows.append({"qid": q.qid, "rank": rank, "rule_id": r.rule_id,
                         "expected": q.rule_key or "refuse", "score": r.confidence.score,
                         "level": r.confidence.level, "correct": correct})  # fmt: skip
    return rows


def calibration(rows: list[dict]) -> dict:
    n = len(rows)
    table = []
    for lo, hi in zip(BINS, BINS[1:], strict=False):
        inside = [r for r in rows if lo <= r["score"] < hi or (hi == 1.0 and r["score"] == 1.0)]
        if inside:
            conf = sum(r["score"] for r in inside) / len(inside)
            acc = sum(r["correct"] for r in inside) / len(inside)
            table.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": len(inside),
                          "mean_confidence": round(conf, 3), "share_correct": round(acc, 3)})
    ece = sum(b["count"] / n * abs(b["share_correct"] - b["mean_confidence"]) for b in table)
    brier = sum((r["score"] - r["correct"]) ** 2 for r in rows) / n
    levels = {}
    for level in ("high", "medium", "low"):
        inside = [r for r in rows if r["level"] == level]
        levels[level] = {"decision": DECISION[level], "count": len(inside),
                         "share_correct": round(sum(r["correct"] for r in inside) / len(inside), 3)
                         if inside else None}  # fmt: skip
    first = [r for r in rows if r["rank"] == 1]
    return {"results": n, "correct": sum(r["correct"] for r in rows),
            "top1_results": len(first), "top1_correct": sum(r["correct"] for r in first),
            "ece": round(ece, 4), "brier": round(brier, 4), "bins": table, "levels": levels}


def plot(rows: list[dict], cal: dict, path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    blue, orange, ink, muted = "#257de0", "#f47230", "#191919", "#666666"  # default slots 1-2
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted,
                         "axes.edgecolor": "#cccccc"})  # fmt: skip
    fig, (ax, hist) = plt.subplots(2, 1, figsize=(6.4, 7), height_ratios=[3, 1.2], sharex=True)
    lo = min(0.5, min(r["score"] for r in rows) // 0.1 / 10)  # zoom onto the scores C3 gives
    ax.plot([lo, 1], [lo, 1], color="#bbbbbb", linestyle="--", linewidth=1.5)
    ax.annotate("perfectly calibrated", (lo + 0.04, lo + 0.075), color=muted, rotation=42,
                fontsize=9)  # fmt: skip
    xs = [b["mean_confidence"] for b in cal["bins"]]
    ys = [b["share_correct"] for b in cal["bins"]]
    ax.plot(xs, ys, color=blue, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2)  # fmt: skip
    for x, y, b in zip(xs, ys, cal["bins"], strict=True):
        ax.annotate(f"{y * 100:.0f}%\nn={b['count']}", (x, y), textcoords="offset points",
                    xytext=(0, -30), ha="center", fontsize=9, color=ink)  # fmt: skip
    ax.set_ylabel("share of results that are correct")
    ax.set_ylim(lo - 0.02, 1.05)
    ax.set_title(f"C3 confidence calibration  (ECE {cal['ece']:.3f}, Brier {cal['brier']:.3f})",
                 loc="left", fontsize=11)  # fmt: skip
    ax.grid(color="#eeeeee", linewidth=1)
    for a in (ax, hist):
        for spine in ("top", "right"):
            a.spines[spine].set_visible(False)
    good = [r["score"] for r in rows if r["correct"]]
    bad = [r["score"] for r in rows if not r["correct"]]
    hist.hist([good, bad], bins=BINS, stacked=True, color=[blue, orange],
              edgecolor="white", linewidth=2, label=["correct", "wrong"])  # fmt: skip
    hist.set_xlabel("confidence score")
    hist.set_ylabel("results")
    hist.set_xlim(lo, 1)
    hist.grid(axis="y", color="#eeeeee", linewidth=1)
    hist.set_axisbelow(True)
    hist.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibration of C3's confidence scores.")
    parser.add_argument("--source", choices=["neo4j", "files"], default="files")
    parser.add_argument("--out", type=Path, default=COMPONENT_DIR / "data" / "evaluation")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)

    _, data = _load_data(args.source)
    gt = COMPONENT_DIR / "ground_truth"
    questions = [q for name in SETS if (gt / name).exists() for q in load_questions(gt, gt / name)]
    rows = label_results(questions, data, args.top_k)
    cal = calibration(rows)
    cal["questions"] = len(questions)

    print(f"{cal['questions']} questions, {cal['results']} results returned "
          f"({cal['correct']} correct); first results {cal['top1_correct']}/"
          f"{cal['top1_results']} correct\n")  # fmt: skip
    print(f"{'confidence':12}{'results':>9}{'mean conf.':>12}{'correct':>9}")
    for b in cal["bins"]:
        print(f"{b['bin']:12}{b['count']:>9}{b['mean_confidence']:>12.3f}"
              f"{b['share_correct'] * 100:>8.1f}%")  # fmt: skip
    print(f"\nECE {cal['ece']:.4f}   Brier {cal['brier']:.4f}\n")
    print(f"{'level':8}{'decision':15}{'results':>8}{'correct':>9}")
    for level, v in cal["levels"].items():
        share = "-" if v["share_correct"] is None else f"{v['share_correct'] * 100:.1f}%"
        print(f"{level:8}{v['decision']:15}{v['count']:>8}{share:>9}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")
    with (args.out / "calibration_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    drew = plot(rows, cal, args.out / "calibration.png")
    print(f"\nWritten to {args.out}" + (" (with calibration.png)" if drew else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
