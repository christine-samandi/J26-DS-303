"""Phase 5: does C3 return the law that applied on the date asked? GraphRAG vs flat RAG.

    python -m evaluation.retrieval                 # uses the graph in Neo4j
    python -m evaluation.retrieval --source files  # rebuilds the graph data from data/ (no Neo4j)

Development set: ground_truth/retrieval_questions.csv -- everyday questions, each with an as-of date
(24 on personal relief and the tax bands, on dates in every version including the first and last
day of each; 8 on the other Fifth Schedule reliefs; 8 that the system must refuse, two of them a
relief asked about on a date it was not in force). The correct answer for each question comes from
the hand-verified version tables in ground_truth/, never from the system. The development set
was used while building retrieval; for an unbiased score, run once on questions written by
people who have not seen the system:  --questions ground_truth/retrieval_questions_heldout.csv

Systems compared on the SAME chunks of the SAME seven Acts:
- Flat RAG (BM25): the standard sparse retriever over all chunks, no graph, no dates;
- Flat RAG (dense): the same embedding model as GraphRAG, nearest chunks by cosine similarity,
  no graph, no dates (shown when the vector index is built: python -m vector_store.index);
- GraphRAG (C3): retrieval_api.graph_backend (hybrid text match: word coverage + dense
  embeddings when built, then the graph neighbourhood and the date filter).
Dense flat RAG and GraphRAG use the same embeddings, so their difference measures what the graph
and versioning add.

Metrics:
- correct evidence @1 / @3: the first (first three) chunks returned include the provision that
  sets the version in force on the date (from the ground-truth source provision);
- precision @k: the share of the first k chunks that are correct evidence (a rule version is
  usually set by one or two chunks, so precision @3 and @5 are capped well below 1);
- MRR: 1 / rank of the first correct chunk (0 if not in the top 5);
- outdated law @1: the first chunk is the provision of a DIFFERENT version of the same rule
  (an older or newer law than the one in force) -- the failure versioning is meant to prevent;
- correct answer: the returned value (amount or every band) and its validity dates equal the
  ground truth (GraphRAG only: flat RAG returns text, not values);
- refused out-of-scope: no result for questions the corpus cannot answer.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from j26_contracts.retrieval import RetrievalRequest
from retrieval_api.lexical import BM25

K = 5
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth"]


@dataclass
class GoldVersion:
    rule_key: str
    version: str
    value: int | float | list[list]
    valid_from: date
    valid_to: date | None
    document_id: str
    provision: str
    kind: str = "amount"  # amount | cap | rate | bands | credit | withholding
    threshold: int | None = None  # withholding: applies above this amount a month
    principal_numbering: bool = False  # provision names the 2017 Act's section, not the Act's


@dataclass
class Question:
    qid: str
    text: str
    day: date
    rule_key: str | None  # None: the system should refuse
    why: str
    gold: GoldVersion | None = None


@dataclass
class Outcome:
    qid: str
    system: str
    chunks: list[str]
    hit1: bool = False
    hit3: bool = False
    p3: float = 0.0
    p5: float = 0.0
    rr: float = 0.0
    outdated1: bool = False
    answered: bool = False
    answer_correct: bool | None = None
    latency_ms: float = 0.0
    note: str = ""
    extra: dict = field(default_factory=dict)


# --- ground truth -------------------------------------------------------------------------


def _rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _d(text: str) -> date | None:
    return date.fromisoformat(text) if text else None


def gold_versions(gt_dir: Path) -> list[GoldVersion]:
    out = [
        GoldVersion("personal_relief", r["version"], int(r["amount_lkr"]), _d(r["valid_from"]),
                    _d(r["valid_to"]), r["source_document_id"], r["source_provision"])
        for r in _rows(gt_dir / "personal_relief_versions.csv")
    ]  # fmt: skip
    bands: dict[str, GoldVersion] = {}
    for r in _rows(gt_dir / "individual_tax_bands.csv"):
        g = bands.setdefault(
            r["version"],
            GoldVersion("individual_income_tax_slabs", r["version"], [], _d(r["valid_from"]),
                        _d(r["valid_to"]), r["source_document_id"], r["source_provision"]),
        )  # fmt: skip
        upper = int(r["upper_lkr"]) if r["upper_lkr"] else None
        g.value.append([int(r["lower_lkr"]), upper, float(r["rate_percent"])])
    for g in bands.values():
        g.kind = "bands"
    reliefs = [
        GoldVersion(r["rule_key"], r["version"],
                    float(r["value"]) if r["value_kind"] == "rate" else int(r["value"]),
                    _d(r["valid_from"]), _d(r["valid_to"]), r["source_document_id"],
                    r["source_provision"], r["value_kind"])
        for r in (_rows(gt_dir / "relief_versions.csv")
                  if (gt_dir / "relief_versions.csv").exists() else [])
    ]  # fmt: skip
    reliefs += [  # qualifying payments (Fifth Schedule para 1): amendments cite the 2017 numbering
        GoldVersion(r["rule_key"], r["version"], int(r["value"]) if r["value"] else None,
                    _d(r["valid_from"]), _d(r["valid_to"]), r["source_document_id"],
                    r["source_provision"], r["value_kind"],
                    principal_numbering=r["source_document_id"] != "DOC-IRA-2017")
        for r in (_rows(gt_dir / "qualifying_payment_versions.csv")
                  if (gt_dir / "qualifying_payment_versions.csv").exists() else [])
    ]  # fmt: skip
    provisions = [
        GoldVersion(r["rule_key"], r["version"],
                    float(r["rate_percent"]) if r["rate_percent"] else None,
                    _d(r["valid_from"]), _d(r["valid_to"]), r["source_document_id"],
                    r["source_provision"], r["value_kind"],
                    int(r["threshold_lkr_per_month"]) if r["threshold_lkr_per_month"] else None,
                    principal_numbering=True)
        for r in (_rows(gt_dir / "provision_versions.csv")
                  if (gt_dir / "provision_versions.csv").exists() else [])
    ]  # fmt: skip
    return out + list(bands.values()) + reliefs + provisions


def load_questions(gt_dir: Path, path: Path | None = None) -> list[Question]:
    golds = gold_versions(gt_dir)
    questions = []
    for r in _rows(path or gt_dir / "retrieval_questions.csv"):
        key = None if r["expected_rule_key"] == "none" else r["expected_rule_key"]
        q = Question(r["qid"], r["question"], date.fromisoformat(r["as_of_date"]), key, r["why"])
        if key:
            (q.gold,) = [
                g
                for g in golds
                if g.rule_key == key
                and g.valid_from <= q.day
                and (g.valid_to is None or q.day <= g.valid_to)
            ]
        questions.append(q)
    return questions


def provision_chunks(g: GoldVersion, chunks: list[dict]) -> set[str]:
    """Chunks of the provision that sets this version, read from the ground-truth row:
    "s.55(2)(a) amending ..." -> section 55 of that Act; "Fifth Schedule para 2(a)" -> that
    Schedule paragraph of the 2017 Act."""
    m = re.match(r"s\.\s*(\d+[A-Z]?)", g.provision)
    if m:
        found = {c["chunk_id"] for c in chunks
                 if c["document_id"] == g.document_id and c.get("section") == m[1]}  # fmt: skip
        if g.document_id == "DOC-IRA-2017" or (found and not g.principal_numbering):
            return found
        # a 2017 section ("s.83A(1A)") stated by an amending Act: the sections of that Act that
        # insert or amend it, found by their margin note
        note = re.compile(rf"\bsection\s+{m[1]}\s+(?:of|in)\b", re.I)
        return {
            c["chunk_id"]
            for c in chunks
            if c["document_id"] == g.document_id and note.search(c.get("marginal_note") or "")
        }
    m = re.match(r"(\w+)\s+Schedule\s+para\s+(\d+)", g.provision, re.I)
    schedule = f"{m[1].upper()} SCHEDULE"
    if g.document_id != "DOC-IRA-2017" and g.principal_numbering:  # an Act amending the Schedule
        note = f"amendment of the {m[1]} schedule".lower()
        return {c["chunk_id"] for c in chunks if c["document_id"] == g.document_id
                and note in (c.get("marginal_note") or "").lower()}  # fmt: skip
    return {
        c["chunk_id"]
        for c in chunks
        if c["document_id"] == g.document_id
        and c.get("schedule") == schedule
        and c.get("paragraph") == m[2]
    }


# --- scoring one answer -------------------------------------------------------------------


def _rank_metrics(o: Outcome, right: set[str], other: set[str]) -> None:
    top = o.chunks[:K]
    o.hit1 = bool(top) and top[0] in right
    o.hit3 = any(c in right for c in top[:3])
    o.p3 = sum(c in right for c in top[:3]) / 3
    o.p5 = sum(c in right for c in top[:5]) / 5
    o.rr = next((1 / (i + 1) for i, c in enumerate(top) if c in right), 0.0)
    o.outdated1 = bool(top) and top[0] in other and top[0] not in right


def _same_value(result, gold: GoldVersion) -> bool:
    if gold.kind == "credit":  # no fixed amount: the user's document gives it
        return result.values is None
    if gold.kind == "condition":  # what may be deducted; a threshold where the Act sets one
        if gold.threshold is None:
            return result.values is None
        return (result.values is not None and result.values.amount is not None
                and result.values.amount.amount == gold.threshold)  # fmt: skip
    if gold.kind == "withholding":
        if gold.value is None:  # rate set by the Commissioner-General
            return result.values is None
        threshold = result.values.amount.amount if result.values and result.values.amount else None
        return (result.values is not None and result.values.rate_percent == gold.value
                and threshold == gold.threshold)  # fmt: skip
    if gold.kind == "cap":
        return result.values.cap is not None and result.values.cap.amount == gold.value
    if gold.kind == "rate":
        return result.values.rate_percent is not None and result.values.rate_percent == gold.value
    if isinstance(gold.value, int):
        return result.values.amount is not None and result.values.amount.amount == gold.value
    bands = [[b.lower, b.upper, float(b.rate_percent)] for b in result.values.bands or []]
    return bands == gold.value


# --- the systems --------------------------------------------------------------------------


def run_flat(questions, chunks, golds_by_rule, index=None, name="flat_rag") -> list[Outcome]:
    """A flat retriever: BM25 by default, or any index with .search(text, k) (dense vectors)."""
    index = index or BM25({c["chunk_id"]: c["text"] for c in chunks})
    out = []
    for q in questions:
        started = time.perf_counter()
        hits = index.search(q.text, K)
        o = Outcome(q.qid, name, [cid for cid, _ in hits])
        o.latency_ms = (time.perf_counter() - started) * 1000
        o.answered = bool(hits)
        if q.gold:
            right = provision_chunks(q.gold, chunks)
            other = set().union(*(provision_chunks(g, chunks) for g in golds_by_rule[q.rule_key]
                                  if g.version != q.gold.version))  # fmt: skip
            _rank_metrics(o, right, other)
        out.append(o)
    return out


def run_graphrag(questions, chunks, golds_by_rule, data) -> list[Outcome]:
    from retrieval_api.graph_backend import retrieve

    out = []
    for q in questions:
        req = RetrievalRequest(schema_version="1.0.0", request_id=q.qid, query_text=q.text,
                               as_of_date=q.day, caller="evaluation")  # fmt: skip
        started = time.perf_counter()
        res = retrieve(req, data)
        evidence = list(dict.fromkeys(c for r in res.results for c in r.evidence.chunk_ids))
        o = Outcome(q.qid, "graphrag", evidence)
        o.latency_ms = (time.perf_counter() - started) * 1000
        o.answered = bool(res.results)
        o.extra = {"warnings": res.warnings,
                   "top": res.results[0].rule_id if res.results else ""}  # fmt: skip
        if q.gold:
            right = provision_chunks(q.gold, chunks)
            other = set().union(*(provision_chunks(g, chunks) for g in golds_by_rule[q.rule_key]
                                  if g.version != q.gold.version))  # fmt: skip
            _rank_metrics(o, right, other)
            top = res.results[0] if res.results else None
            o.answer_correct = bool(
                top
                and top.rule_key == q.rule_key
                and top.validity.in_force_on_as_of_date
                and top.validity.valid_from == q.gold.valid_from
                and top.validity.valid_to == q.gold.valid_to
                and _same_value(top, q.gold)
            )
        out.append(o)
    return out


# --- summary ------------------------------------------------------------------------------


def summarise(questions, outcomes: list[Outcome]) -> dict:
    by_q = {q.qid: q for q in questions}
    pos = [o for o in outcomes if by_q[o.qid].rule_key]
    neg = [o for o in outcomes if not by_q[o.qid].rule_key]

    def rate(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    s = {
        "answerable_questions": len(pos),
        "out_of_scope_questions": len(neg),
        "correct_evidence_at_1": rate([o.hit1 for o in pos]),
        "correct_evidence_at_3": rate([o.hit3 for o in pos]),
        "precision_at_1": rate([o.hit1 for o in pos]),
        "precision_at_3": rate([o.p3 for o in pos]),
        "precision_at_5": rate([o.p5 for o in pos]),
        "mrr": rate([o.rr for o in pos]),
        "outdated_law_at_1": rate([o.outdated1 for o in pos]),
        "refused_out_of_scope": rate([not o.answered for o in neg]),
        "mean_latency_ms": round(statistics.mean(o.latency_ms for o in outcomes), 2),
    }
    if any(o.answer_correct is not None for o in pos):
        s["correct_answer"] = rate([bool(o.answer_correct) for o in pos])
        s["answered_out_of_scope"] = [o.qid for o in neg if o.answered]
        s["wrong_answers"] = [o.qid for o in pos if not o.answer_correct]
    return s


def report(systems: dict[str, dict]) -> str:
    """One column per system; the last one is GraphRAG."""

    def pct(x):
        return "n/a" if x is None else f"{x * 100:5.1f}%"

    names = {"flat_rag": "Flat RAG (BM25)", "flat_rag_dense": "Flat RAG (dense)",
             "graphrag": "GraphRAG (C3)"}  # fmt: skip
    graph = systems["graphrag"]
    rows = [
        ("Correct evidence @1 (precision @1)", lambda s: pct(s["correct_evidence_at_1"])),
        ("Correct evidence @3", lambda s: pct(s["correct_evidence_at_3"])),
        ("Precision @3", lambda s: pct(s["precision_at_3"])),
        ("Precision @5", lambda s: pct(s["precision_at_5"])),
        ("MRR (top 5)", lambda s: f"{s['mrr']:.3f}"),
        ("Outdated law @1 (lower is better)", lambda s: pct(s["outdated_law_at_1"])),
        ("Correct answer (value + dates)",
         lambda s: pct(s["correct_answer"]) if "correct_answer" in s else "text only"),
        ("Out-of-scope questions refused", lambda s: pct(s["refused_out_of_scope"])),
        ("Mean latency per question (ms)", lambda s: f"{s['mean_latency_ms']:.1f}"),
    ]  # fmt: skip
    head = (f"{graph['answerable_questions']} answerable + {graph['out_of_scope_questions']} "
            "out-of-scope questions, each with an as-of date (2019-2026)\n")  # fmt: skip
    lines = [head, f"{'':36}" + "".join(f" {names.get(n, n):>17}" for n in systems)]
    lines += [f"{name:36}" + "".join(f" {fmt(s):>17}" for s in systems.values())
              for name, fmt in rows]  # fmt: skip
    if graph.get("wrong_answers"):
        lines.append(f"\nGraphRAG wrong answers: {', '.join(graph['wrong_answers'])}")
    if graph.get("answered_out_of_scope"):
        lines.append(f"GraphRAG answered out-of-scope: {', '.join(graph['answered_out_of_scope'])}")
    return "\n".join(lines)


def _load_data(source: str):
    from c3_common.config import get_settings
    from knowledge_graph.build import load_extracted

    settings = get_settings()
    chunks = load_extracted(settings.extracted_dir)
    if source == "neo4j":
        from retrieval_api.graph_backend import graph

        return chunks, graph()  # with the vector index, when built
    from data_collection.sources import load_registry
    from entity_recognition.chunking import load_chunks
    from knowledge_graph.build import graph_rows
    from knowledge_graph.versions import build_versions
    from retrieval_api.graph_backend import from_rows, load_vectors

    versions = build_versions(load_chunks(settings.processed_dir))
    from data_collection.notices import load_notices

    data = from_rows(graph_rows(chunks, versions, load_registry().documents,
                                load_notices(settings.processed_dir)))  # fmt: skip
    data.vectors = load_vectors()
    return chunks, data


def main(argv: list[str] | None = None) -> int:
    from c3_common.config import COMPONENT_DIR

    parser = argparse.ArgumentParser(description="Evaluate retrieval: GraphRAG vs flat RAG.")
    parser.add_argument("--source", choices=["neo4j", "files"], default="neo4j")
    parser.add_argument("--out", type=Path, default=COMPONENT_DIR / "data" / "evaluation")
    parser.add_argument(
        "--questions", type=Path, help="another question file, same columns (e.g. a held-out set)"
    )
    args = parser.parse_args(argv)

    gt_dir = COMPONENT_DIR / "ground_truth"
    questions = load_questions(gt_dir, args.questions)
    golds_by_rule: dict[str, list[GoldVersion]] = {}
    for g in gold_versions(gt_dir):
        golds_by_rule.setdefault(g.rule_key, []).append(g)
    chunks, data = _load_data(args.source)
    if not chunks:
        print("No extracted chunks. Run: python -m entity_recognition.extract")
        return 1

    run_graphrag(questions[:1], chunks, golds_by_rule, data)  # warm-up (spaCy start-up)
    runs = {"flat_rag": run_flat(questions, chunks, golds_by_rule)}
    if data.vectors:  # same embeddings as GraphRAG, no graph
        runs["flat_rag_dense"] = run_flat(questions, chunks, golds_by_rule, data.vectors,
                                          "flat_rag_dense")  # fmt: skip
    else:
        print("No vector index (python -m vector_store.index): GraphRAG uses text coverage only,"
              " dense flat RAG is skipped.\n")  # fmt: skip
    runs["graphrag"] = run_graphrag(questions, chunks, golds_by_rule, data)
    scores = {name: summarise(questions, outs) for name, outs in runs.items()}
    if data.vectors:
        scores["graphrag"]["embedding_model"] = data.vectors.model
    print(report(scores))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "retrieval_scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    with (args.out / "retrieval_per_question.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["qid", "question", "as_of_date", "expected", "system", "hit@1", "hit@3",
                    "outdated@1", "answered", "answer_correct", "top_chunks", "note"])  # fmt: skip
        by_q = {q.qid: q for q in questions}
        for o in (o for outs in runs.values() for o in outs):
            q = by_q[o.qid]
            expected = f"{q.rule_key} {q.gold.version}" if q.gold else "refuse"
            w.writerow([o.qid, q.text, q.day, expected, o.system, o.hit1, o.hit3, o.outdated1,
                        o.answered, "" if o.answer_correct is None else o.answer_correct,
                        " ".join(o.chunks[:3]), o.extra.get("top", "")])  # fmt: skip
    print(f"\nScores and per-question results written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
