"""GraphRAG retrieval over the C3 knowledge graph (C3_MODE=graphrag).

    python -m retrieval_api.graph_backend "personal relief" --date 2024-06-01 [--history]

How a request is answered:
1. Text match: score every chunk against the question -- the share of its informative words
   the chunk contains (retrieval_api.lexical) and, when the vector index is built, how close
   the chunk is in meaning (vector_store.index, dense embeddings): hybrid retrieval.
2. Graph match: each rule has a neighbourhood in the graph -- the chunks that DEFINE its
   versions (direct evidence) and the chunks that belong to, AMEND or REFER TO the same
   provisions (one hop away). A rule's relevance is its best-matching chunk (one hop away
   counts 0.8). Words that name a rule ("tax slabs", "solar panels") also select it; a bare
   "relief" selects every relief (personal relief first). When the question names a rule,
   only the rules it names are returned.
3. Time: of each relevant rule, the version in force on `as_of_date` is returned (with
   `include_history`, the other versions too, marked not in force).
4. Every result carries structured values (amount, cap, rate or bands), the citation, validity
   dates, the evidence (chunk IDs, verbatim text, graph path) and a confidence score.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from functools import cache

from j26_contracts.retrieval import (
    SCHEMA_VERSION,
    AppliesTo,
    Confidence,
    ConfidenceComponents,
    Evidence,
    GraphEdge,
    Guidance,
    MatchedEntity,
    Metadata,
    Money,
    QueryEcho,
    RetrievalOutput,
    RetrievalRequest,
    RetrievedRule,
    RuleValues,
    SlabBand,
    Source,
    Validity,
)
from knowledge_graph import capital_allowances as allowances
from knowledge_graph import qualifying_payments as qualifying
from knowledge_graph.guidance import citation as guidance_citation
from knowledge_graph.provisions import PROVISIONS
from knowledge_graph.reliefs import RELIEFS
from retrieval_api.lexical import LexicalIndex, tokens

MIN_RELEVANCE = 0.6  # below this a rule is not returned for a text query
NEAR_WEIGHT = 0.8  # a chunk one hop away in the graph counts a little less than evidence
WEIGHTS = {"semantic_similarity": 0.35, "graph_match": 0.25, "extraction_confidence": 0.15,
           "temporal_match": 0.25}  # fmt: skip
CONFIDENCE_METHOD = (
    "weighted sum (provisional, calibrated in Phase 5): 0.35 text similarity + 0.25 graph match "
    "+ 0.15 extraction confidence + 0.25 temporal match; high >= 0.80, medium >= 0.50"
)
# Hybrid text similarity, when the vector index is built: (1 - DENSE_WEIGHT) x word coverage
# + DENSE_WEIGHT x meaning (cosine of the embeddings, rescaled so an unrelated chunk scores 0 and
# a paraphrase of it 1). Set from the ablation in evaluation.hybrid_ablation (C3_DENSE_WEIGHT).
DENSE_WEIGHT = float(os.getenv("C3_DENSE_WEIGHT", "0"))
COSINE_FLOOR, COSINE_CEILING = 0.55, 0.85
# A relief or provision rule needs the question to name it (a keyword) -- or, when MEANING_COSINE
# is set, to mean it: the rule's own words (its title, and what each version says) at least this
# close (raw cosine) count as naming it. A whole chunk is not enough: one Schedule paragraph lists
# several reliefs. Off by default: with bge-small and bge-base a correct rule was not reliably
# closer than a wrong one, so the gate opened out-of-scope questions (evaluation.dense_tuning).
MEANING_COSINE = float(os.environ["C3_MEANING_COSINE"]) if os.getenv("C3_MEANING_COSINE") else None
KEYWORDS = {  # words that name a rule directly
    "personal_relief": ["personal relief", "tax free", "tax-free", "without paying tax",
                        "without paying any tax", "tax threshold", "pay no tax"],
    "individual_income_tax_slabs": ["slab", "band", "bracket", "tax rate", "rates of tax",
                                    "progressive", "tax table", "income tax rate", "how much tax",
                                    "tax payable", "tax on my", "tax do i pay"],
} | {key: list(r.keywords) for key, r in RELIEFS.items()} | {
    key: list(p.keywords) for key, p in PROVISIONS.items()
} | {key: list(q.keywords) for key, q in qualifying.SPECS.items()}  # fmt: skip
QUALIFYING = set(qualifying.SPECS)  # Fifth Schedule para 1: deducted, not reliefs
CLASSES = {allowances.rule_key(cls): list(words) for cls, words in allowances.KEYWORDS.items()}
GENERIC_RELIEF = ["relief", "allowance", "deduction"]  # any relief
DEFAULT_RELIEF = "personal_relief"  # what a bare "relief" means first: everyone gets it
RATE_TYPES = {"tax_slab": {"tax_slab", "tax_rate"}}  # a slab rule also answers "tax_rate"


@dataclass
class GraphData:
    """What retrieval needs from the graph, loaded once."""

    versions: list[dict]
    chunks: dict[str, dict]
    neighbourhood: dict[str, dict[str, set[str]]]  # rule_key -> {"direct": ..., "near": ...}
    corpus_version: str
    vectors: object | None = None  # vector_store.index.VectorIndex, when built
    guidance: dict[str, list[dict]] = field(default_factory=dict)  # rule_id -> IRD notice items
    index: LexicalIndex = field(init=False)

    def __post_init__(self):
        self.index = LexicalIndex({cid: c["text"] for cid, c in self.chunks.items()})


# --- loading ------------------------------------------------------------------------------

VERSIONS_QUERY = """
MATCH (v:RuleVersion)-[:VERSION_OF]->(r:Rule)
MATCH (v)-[:DEFINED_IN {primary: true}]->(c:Chunk)-[:PART_OF]->(:Provision)-[:PART_OF]->(d:Document)
OPTIONAL MATCH (v)-[:HAS_BAND]->(b:Band)
OPTIONAL MATCH (v)-[:APPLIES_TO]->(t:TaxpayerCategory)
OPTIONAL MATCH (v)-[:DEFINED_IN]->(e:Chunk)
OPTIONAL MATCH (v)-[:SUPERSEDES]->(prev:RuleVersion)
OPTIONAL MATCH (nxt:RuleVersion)-[:SUPERSEDES]->(v)
OPTIONAL MATCH (c)-[:AMENDS]->(ap:Provision)
RETURN v {.*} AS v, r {.*} AS rule, d {.*} AS doc,
       c {.chunk_id, .section, .subsection, .schedule, .paragraph, .page_start, .page_end,
          .text} AS chunk,
       collect(DISTINCT b {.`order`, .lower, .upper, .rate_percent}) AS bands,
       collect(DISTINCT t.name) AS categories, collect(DISTINCT e.chunk_id) AS evidence,
       prev.rule_id AS supersedes, nxt.rule_id AS superseded_by,
       collect(DISTINCT ap.segment_id) AS amends
"""
NEIGHBOURHOOD_QUERY = """
MATCH (r:Rule)<-[:VERSION_OF]-(:RuleVersion)-[:DEFINED_IN]->(e:Chunk)
OPTIONAL MATCH (e)-[:PART_OF|AMENDS]->(:Provision)<-[:PART_OF|AMENDS|REFERS_TO]-(n:Chunk)
RETURN r.rule_key AS rule_key, collect(DISTINCT e.chunk_id) AS direct,
       collect(DISTINCT n.chunk_id) AS near
"""
CHUNKS_QUERY = "MATCH (c:Chunk) RETURN c.chunk_id AS chunk_id, c.text AS text"
GUIDANCE_QUERY = """
MATCH (g:Guidance)-[:EXPLAINS]->(v:RuleVersion), (g)-[:PART_OF]->(d:Document)
RETURN v.rule_id AS rule_id, g {.*} AS g, d.document_id AS document_id, d.title AS title,
       d.document_type AS document_type, d.url AS url
"""


def _guidance_by_version(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in sorted(rows, key=lambda r: (str(r["published_date"]), r["chunk_id"])):
        out.setdefault(r["rule_id"], []).append(r)
    return out


def _native(value):
    return value.to_native() if hasattr(value, "to_native") else value


def from_neo4j(driver) -> GraphData:
    rows, _, _ = driver.execute_query(VERSIONS_QUERY)
    versions = []
    for r in rows:
        # Neo4j does not store null properties: a missing valid_to / amount means null
        v = {
            "valid_to": None,
            "amount": None,
            "cap": None,
            "rate_percent": None,
            "value_kind": None,
            "threshold": None,
            "threshold_period": None,
            "summary": None,
            "provision_ref": None,
        } | {k: _native(x) for k, x in r["v"].items()}
        versions.append(
            v | {"rule": r["rule"], "doc": {k: _native(x) for k, x in r["doc"].items()},
                 "chunk": r["chunk"], "bands": sorted(r["bands"], key=lambda b: b["order"]),
                 "categories": sorted(r["categories"]), "evidence": r["evidence"],
                 "supersedes": r["supersedes"], "superseded_by": r["superseded_by"],
                 "amends": r["amends"]}
        )  # fmt: skip
    hood, _, _ = driver.execute_query(NEIGHBOURHOOD_QUERY)
    chunks, _, _ = driver.execute_query(CHUNKS_QUERY)
    notes, _, _ = driver.execute_query(GUIDANCE_QUERY)
    guidance = [{k: _native(x) for k, x in r["g"].items()} | {
        "rule_id": r["rule_id"], "document_id": r["document_id"], "document_title": r["title"],
        "document_type": r["document_type"], "url": r["url"]} for r in notes]  # fmt: skip
    return GraphData(
        versions=versions,
        chunks={c["chunk_id"]: {"text": c["text"]} for c in chunks},
        neighbourhood={
            h["rule_key"]: {"direct": set(h["direct"]), "near": set(h["near"]) - set(h["direct"])}
            for h in hood
        },
        corpus_version=f"neo4j:{len({v['doc']['document_id'] for v in versions})}-acts-with-rules"
        f":{len(chunks)}-chunks",
        guidance=_guidance_by_version(guidance),
    )


def from_rows(rows: dict) -> GraphData:
    """The same data straight from knowledge_graph.build.graph_rows (tests, no database)."""
    chunks = {c["chunk_id"]: c for c in rows["chunks"]}
    docs = {d["document_id"]: d for d in rows["documents"]}
    rules = {r["rule_key"]: r for r in rows["rules"]}
    links = [(c["chunk_id"], c["segment_id"]) for c in rows["chunks"]]
    links += [(a["chunk_id"], a["segment_id"]) for a in rows["amends"]]
    links_with_refs = links + [(x["chunk_id"], x["segment_id"]) for x in rows["refers_to"]]
    by_id = {v["rule_id"]: v for v in rows["versions"]}
    versions = []
    for v in rows["versions"]:
        rid = v["rule_id"]
        c = chunks[v["source_chunk_id"]]
        versions.append(
            v | {"valid_from": date.fromisoformat(v["valid_from"]),
                 "valid_to": date.fromisoformat(v["valid_to"]) if v["valid_to"] else None,
                 "rule": rules[v["rule_key"]], "doc": docs.get(c["document_id"], {}),
                 "chunk": c,
                 "bands": sorted((b for b in rows["bands"] if b["rule_id"] == rid),
                                 key=lambda b: b["order"]),
                 "categories": sorted(a["category"] for a in rows["applies_to"]
                                      if a["rule_id"] == rid),
                 "evidence": [d["chunk_id"] for d in rows["defined_in"] if d["rule_id"] == rid],
                 "supersedes": next((s["previous"] for s in rows["supersedes"]
                                     if s["rule_id"] == rid), None),
                 "superseded_by": next((s["rule_id"] for s in rows["supersedes"]
                                        if s["previous"] == rid), None),
                 "amends": [a["segment_id"] for a in rows["amends"]
                            if a["chunk_id"] == c["chunk_id"]]}
        )  # fmt: skip
    hood: dict[str, dict[str, set[str]]] = {}
    for d in rows["defined_in"]:
        key = by_id[d["rule_id"]]["rule_key"]
        hood.setdefault(key, {"direct": set(), "near": set()})["direct"].add(d["chunk_id"])
    for h in hood.values():
        provisions = {seg for cid, seg in links if cid in h["direct"]}
        h["near"] = {cid for cid, seg in links_with_refs if seg in provisions} - h["direct"]
    return GraphData(versions, {k: {"text": c["text"]} for k, c in chunks.items()}, hood,
                     f"rows:{len(chunks)}-chunks",
                     guidance=_guidance_by_version(rows.get("guidance", [])))  # fmt: skip


@cache
def graph() -> GraphData:
    """Loaded on the first request (restart the API after rebuilding the graph)."""
    from knowledge_graph.connection import get_driver

    with get_driver() as driver:
        driver.verify_connectivity()
        data = from_neo4j(driver)
    data.vectors = load_vectors()
    return data


def load_vectors():
    """The dense vector index if it is built and its packages are installed, else None."""
    try:
        from vector_store.index import VectorIndex
    except ImportError:
        return None
    return VectorIndex.load()


def meaning(cosine: float | None) -> float:
    """Cosine similarity rescaled: 0 for an unrelated chunk, 1 for a paraphrase of it."""
    if cosine is None:
        return 0.0
    return min(max((cosine - COSINE_FLOOR) / (COSINE_CEILING - COSINE_FLOOR), 0.0), 1.0)


def similarity(coverage: float, cosine: float | None) -> float:
    """Hybrid text similarity of a question and a chunk, 0..1."""
    if cosine is None:
        return coverage
    return (1 - DENSE_WEIGHT) * coverage + DENSE_WEIGHT * meaning(cosine)


# --- scoring ------------------------------------------------------------------------------


@dataclass
class Match:
    relevance: float
    coverage: float  # semantic_similarity component
    graph_match: float
    chunk_id: str | None  # best matching chunk
    meaning: float = 0.0  # cosine of the question with the rule's own words (when gated)


NOT_INDIVIDUALS = {"company", "partnership", "trust", "charitable_institution"}
# "I work for a US company": the company is who pays the individual, not who is taxed
WORKS_FOR = re.compile(
    r"\b(?:work\w*|employ\w*|job|freelanc\w*|contract\w*|paid|consult\w*)\b[^.?!]{0,30}?"
    r"\b(?:for|at|with|by|from|in)\s+(?:a|an|the)\s+(?:[\w.&-]+\s+){0,2}?compan(?:y|ies)\b"
)

# "I donated to a charitable institution": the charity receives the gift; the donor is taxed
DONATES_TO = re.compile(
    r"\b(?:donat\w*|gave|give|gift\w*|contribut\w*)\b[^.?!]{0,40}?\b(?:to|for)\s+"
    r"(?:a|an|the)\s+(?:[\w'.&-]+\s+){0,3}?(?:charit\w*|institution|trust|fund)\b"
)


def _asks_about_others(text: str) -> bool:
    """The question names only taxpayers who are not individuals ("tax rate for companies")."""
    from entity_recognition.extract import extract_entities

    text = DONATES_TO.sub(" ", WORKS_FOR.sub(" ", text.lower()))
    text = re.sub(r"\bcorporat(?:e|ion|ions)\b", "company", text)  # "corporate income tax"
    named = {e.value for e in extract_entities(text) if e.label == "TAXPAYER_CATEGORY"}
    return bool(named) and named <= NOT_INDIVIDUALS


def _rule_matches(req: RetrievalRequest, data: GraphData) -> dict[str, Match]:
    """rule_key -> how well the rule matches the request (before looking at dates)."""
    keys = {v["rule_key"]: v["rule"] for v in data.versions}
    if req.rule_types:
        wanted = set(req.rule_types)
        keys = {k: r for k, r in keys.items()
                if wanted & RATE_TYPES.get(r["rule_type"], {r["rule_type"]})}  # fmt: skip
    if not req.query_text:
        return {k: Match(1.0, 1.0, 1.0, None) for k in keys}
    if _asks_about_others(req.query_text):  # both modelled rules are for individuals
        return {}

    text = req.query_text.lower()
    stems = " ".join(tokens(text))
    dense = data.vectors.similarity(req.query_text) if data.vectors else {}
    matches, named, every_class = {}, set(), set()
    for key, rule in keys.items():
        hood = data.neighbourhood.get(key, {"direct": set(), "near": set()})
        best = Match(0.0, 0.0, 0.0, None)
        for cid in hood["direct"] | hood["near"]:
            cov = similarity(data.index.coverage(req.query_text, cid), dense.get(cid))
            weight = 1.0 if cid in hood["direct"] else NEAR_WEIGHT
            if cov * weight > best.relevance:
                best = Match(cov * weight, cov, weight, cid)
        gate = MEANING_COSINE if data.vectors else None
        means = _rule_meaning(req.query_text, key, data) if gate is not None else 0.0
        best.meaning = means
        strong = gate is not None and means >= gate
        if strong:  # as sure as a one-word keyword
            best.relevance = max(best.relevance, 0.7 + 0.1 * meaning(means))
            best.coverage = max(best.coverage, meaning(means))  # the text similarity shown
            best.graph_match = best.graph_match or 1.0
        hits = [k for k in KEYWORDS.get(key, []) if _says(k, text, stems)]
        if key in CLASSES:  # capital allowance for one asset class: its asset and its cost
            costs = any(_says(k, text, stems) for k in allowances.ASSET_COST)
            hits = [k for k in CLASSES[key] if _says(k, text, stems)] if costs else []
            if not hits and any(_says(k, text, stems) for k in allowances.GENERIC):
                best.relevance = max(best.relevance, 0.65)  # "capital allowance rates": every class
                best.graph_match = best.graph_match or 0.6
                matches[key] = best
                named.add(key)
                every_class.add(key)
                continue
        if hits:  # a phrase ("personal relief") names the rule more surely than one word
            named.add(key)
            best.relevance = max(best.relevance, 0.9 if any(" " in k for k in hits) else 0.8)
            best.graph_match = best.graph_match or 0.6
        elif key in QUALIFYING and any(_says(k, text, stems) for k, keys in
                                       qualifying.GENERIC.items() if key in keys):  # fmt: skip
            best.relevance = max(best.relevance, 0.65)  # "donations": each kind of donation
            best.graph_match = best.graph_match or 0.6
        elif rule["rule_type"] == "relief" and any(_says(k, text, stems) for k in GENERIC_RELIEF):
            best.relevance = max(best.relevance, 0.7 if key == DEFAULT_RELIEF else 0.65)
            best.graph_match = best.graph_match or 0.6
        elif strong:
            pass  # no keyword, but the question means what the rule's own text says
        elif rule["rule_type"] == "relief":  # a relief only when the question asks about one:
            continue  # "tax on lottery winnings" shares words with relief text, but is not one
        elif key in PROVISIONS or key in CLASSES or key in QUALIFYING:  # likewise a credit: s.84
            continue  # lists lottery winnings and "income tax" is in every section
        if best.relevance >= MIN_RELEVANCE:
            matches[key] = best
    if named & QUALIFYING and not re.search(r"\bloss", text):  # "carry forward my donation":
        named.discard("business_losses")  # the donation rule carries it, not business losses
        matches.pop("business_losses", None)
    if named - set(CLASSES) - {"capital_allowances"}:  # "repairs to my shop building": the
        named -= set(CLASSES)  # repairs rule; the building is what was repaired, not bought
    if named:  # "relief for solar panels": the solar relief, not every relief
        matches = {k: m for k, m in matches.items() if k in named}
    if (set(matches) & set(CLASSES)) - every_class:  # "a van": that class, not every class
        matches = {k: m for k, m in matches.items() if k not in every_class}
    general = matches.get("capital_allowances", Match(0, 0, 0, None)).relevance
    for key in (set(matches) & set(CLASSES)) - every_class:  # the class's rate before s.16
        matches[key].relevance = max(matches[key].relevance, general + 0.01)
    return matches


def _rule_texts(key: str, data: GraphData) -> list[str]:
    """What the rule says in its own words: title and each version's text and wording."""
    texts = []
    for v in data.versions:
        if v["rule_key"] == key:
            texts += [v["rule"]["title"], _text(v), v["matched_text"]]
    return list(dict.fromkeys(t for t in texts if t))


def _rule_meaning(query: str, key: str, data: GraphData) -> float:
    texts = _rule_texts(key, data)
    return max((meaning(c) for c in data.vectors.text_similarity(query, texts)), default=0.0)


def _says(keyword: str, text: str, stems: str) -> bool:
    """The question uses this word or phrase (whole words; plural or stemmed forms too)."""
    pattern = rf"\b{re.escape(keyword)}(?:e?s)?\b"
    return bool(re.search(pattern, text) or re.search(pattern, stems))


def _confidence(match: Match, extraction: float, in_force: bool) -> Confidence:
    parts = {
        "semantic_similarity": round(match.coverage, 3),
        "graph_match": round(match.graph_match, 3),
        "extraction_confidence": round(extraction, 3),
        "temporal_match": 1.0 if in_force else 0.0,
    }
    score = round(sum(WEIGHTS[k] * v for k, v in parts.items()), 3)
    level = "high" if score >= 0.8 else "medium" if score >= 0.5 else "low"
    return Confidence(score=score, level=level, components=ConfidenceComponents(**parts))


# --- building one result ------------------------------------------------------------------


def _kind(v: dict) -> str:
    if v.get("bands"):
        return "bands"
    return v.get("value_kind") or "amount"


def _values(v: dict) -> RuleValues | None:
    if _kind(v) == "credit":  # the amount is what was deducted: on the user's document
        return None
    if _kind(v) == "condition":  # what may be deducted; a threshold where the Act sets one
        if not v.get("threshold"):
            return None
        period = v.get("threshold_period") or "one_off"
        return RuleValues(amount=Money(amount=v["threshold"], currency="LKR", period=period))
    if _kind(v) == "withholding":
        if v.get("rate_percent") is None:  # rate set by the Commissioner-General
            return None
        threshold = v.get("threshold")
        return RuleValues(
            rate_percent=v["rate_percent"],
            amount=Money(amount=threshold, currency="LKR", period="month") if threshold else None,
        )
    if _kind(v) == "cap":
        return RuleValues(cap=Money(amount=v["cap"], currency="LKR", period="year_of_assessment"))
    if _kind(v) == "rate":
        return RuleValues(rate_percent=v["rate_percent"])
    if v.get("bands"):
        bands = [
            SlabBand(order=b["order"], lower=b["lower"], upper=b["upper"],
                     rate_percent=b["rate_percent"])
            for b in v["bands"]
        ]  # fmt: skip
        return RuleValues(bands=bands)
    return RuleValues(amount=Money(amount=v["amount"], currency="LKR", period="year_of_assessment"))


def _text(v: dict) -> str:
    if v.get("summary"):  # provision rules: what the section says, read from the Act
        return f"{v['summary']} Legal basis: {v['rule']['conditions']}."
    if v.get("bands"):
        parts = []
        for b in v["bands"]:
            if b["upper"] is None:
                parts.append(f"{b['rate_percent']:g}% above Rs. {b['lower']:,}")
            else:
                parts.append(f"{b['rate_percent']:g}% on Rs. {b['lower']:,} - {b['upper']:,}")
        return ("The taxable income of a resident or non-resident individual for a year of "
                "assessment is taxed at: " + "; ".join(parts) + ".")  # fmt: skip
    if v["rule_key"] == "personal_relief":
        return (f"A resident individual is entitled to a personal relief of Rs. {v['amount']:,} "
                "for each year of assessment. A non-resident individual is entitled to it only "
                "if a citizen of Sri Lanka (s.52(3)); a non-resident gets no other "
                "relief.")  # fmt: skip
    rule = v["rule"]
    who = f" Who can claim: {rule['conditions']}." if rule.get("conditions") else ""
    if _kind(v) == "cap":
        return (f"{rule['title']}: up to Rs. {v['cap']:,} for each year of assessment, and not "
                f"more than {rule.get('limited_to') or 'the amount concerned'}.{who}")  # fmt: skip
    if _kind(v) == "rate":
        return f"{rule['title']}: {v['rate_percent']:g}% of {rule.get('limited_to')}.{who}"
    return f"{rule['title']}: Rs. {v['amount']:,} for each year of assessment.{who}"


def _source(v: dict) -> Source:
    doc, c = v["doc"], v["chunk"]
    provision = v["rule"]["provision"]
    ref = v.get("provision_ref")  # provision rules: "s.83A(1A)"
    if ref and doc.get("document_id") == "DOC-IRA-2017":
        where = ref
    elif c.get("schedule") and v["rule_key"] in RELIEFS:  # name the subparagraph: "para 2(c)"
        where = provision.replace(", paragraph ", " para ")
    elif c.get("schedule"):
        where = f"{c['schedule'].title()} para {c['paragraph']}"
    else:
        where = f"s.{c['section']}" + (f"({c['subsection']})" if c.get("subsection") else "")
    citation = f"{doc['title']}, {where}"
    if ref and doc.get("document_id") != "DOC-IRA-2017":  # the amending Act's section
        citation += f" ({ref} of Act No. 24 of 2017)"
    elif v.get("amends"):
        citation += f" (amending {provision} of Act No. 24 of 2017)"
    end = c.get("page_end")
    citation += (f", pp.{c['page_start']}-{end}" if end and end != c["page_start"]
                 else f", p.{c['page_start']}")  # fmt: skip
    return Source(
        document_id=doc["document_id"], document_title=doc["title"],
        document_type=doc["document_type"], act_number=doc.get("act_number"),
        section=c.get("section"), subsection=c.get("subsection"),
        paragraph=c.get("paragraph"), schedule=c.get("schedule"), page=c.get("page_start"),
        citation=citation,
        published_date=date.fromisoformat(str(doc["certified_date"]))
        if doc.get("certified_date") else None,
        url=doc.get("url"),
    )  # fmt: skip


def _entities(text: str) -> tuple[list[MatchedEntity], float]:
    from entity_recognition.extract import extract_entities

    found = extract_entities(text)
    if not found:
        return [], 0.9
    return (
        [MatchedEntity(text=e.text, label=e.label) for e in found],
        sum(e.confidence for e in found) / len(found),
    )


def _guidance(rows: list[dict]) -> list[Guidance] | None:
    """IRD notice items explaining this version, oldest first (None when there are none)."""
    return [Guidance(
        document_id=g["document_id"], document_title=g["document_title"],
        document_type=g["document_type"], reference=g["reference"],
        published_date=g["published_date"], item=g["item"], heading=g.get("heading"),
        chunk_id=g["chunk_id"], text=g["text"], citation=guidance_citation(g), url=g.get("url"),
    ) for g in rows] or None  # fmt: skip


def _result(v: dict, match: Match, day: date,
            guidance: list[dict] | None = None) -> RetrievedRule:  # fmt: skip
    in_force = v["valid_from"] <= day and (v["valid_to"] is None or day <= v["valid_to"])
    entities, extraction = _entities(v["matched_text"])
    c = v["chunk"]
    path = [
        GraphEdge(from_=v["rule_id"], relation="DEFINED_IN", to=c["chunk_id"]),
        GraphEdge(from_=c["chunk_id"], relation="PART_OF", to=v["doc"]["document_id"]),
    ]
    path += [GraphEdge(from_=c["chunk_id"], relation="AMENDS", to=seg) for seg in v["amends"]]
    path += [GraphEdge(from_=v["rule_id"], relation="APPLIES_TO", to=t) for t in v["categories"]]
    if v.get("supersedes"):
        path.append(GraphEdge(from_=v["rule_id"], relation="SUPERSEDES", to=v["supersedes"]))
    evidence = list(dict.fromkeys([c["chunk_id"]] + list(v["evidence"])))
    return RetrievedRule(
        rank=1,
        rule_id=v["rule_id"],
        rule_key=v["rule_key"],
        rule_type=v["rule"]["rule_type"],
        title=v["rule"]["title"],
        text=_text(v),
        values=_values(v),
        applies_to=AppliesTo(
            income_types=list(v["income_types"]), taxpayer_categories=v["categories"] or ["any"]
        ),  # fmt: skip
        source=_source(v),
        validity=Validity(
            valid_from=v["valid_from"],
            valid_to=v["valid_to"],
            status=v["status"],
            in_force_on_as_of_date=in_force,
            superseded_by=v.get("superseded_by"),
            supersedes=v.get("supersedes"),
            changed_by_document_id=v["source_document_id"],
        ),  # fmt: skip
        confidence=_confidence(match, extraction, in_force),
        evidence=Evidence(
            chunk_ids=evidence,
            matched_text=v["matched_text"],
            graph_path=path,
            matched_entities=entities or None,
        ),  # fmt: skip
        guidance=_guidance(guidance or []),
    )


# --- the request --------------------------------------------------------------------------


# who the question is about, when the request does not say (s.52(2) and (3))
ABROAD = re.compile(r"\bnon[- ]?resident\b|\bnot (?:a )?resident\b|\b(?:live|living|lives|"
                    r"work|working|works|settled|based)\s+(?:abroad|overseas|outside sri lanka)"
                    r"|\b(?:live|living|lives|work|working|works)\s+in\s+(?:dubai|qatar|the uae"
                    r"|australia|canada|the uk|england|italy|japan|korea|the us|america)\b",
                    )  # fmt: skip
EITHER = re.compile(r"\bresident or non[- ]?resident\b|\bnon[- ]?resident or resident\b")
NOT_CITIZEN = re.compile(r"\bforeigner\b|\bforeign (?:national|citizen)\b|\bnon[- ]citizen\b"
                         r"|\bnot (?:a )?(?:sri lankan )?citizen\b|\bnot sri lankan\b"
                         r"|\b(?:indian|british|chinese|american|australian|german) "
                         r"(?:citizen|national)\b")  # fmt: skip


def taxpayer_category(req: RetrievalRequest) -> str | None:
    """The request's category, or a non-resident the question describes ("I work in Dubai")."""
    if req.taxpayer_category and req.taxpayer_category != "any":
        return req.taxpayer_category
    text = (req.query_text or "").lower()
    return "non_resident_individual" if ABROAD.search(text) and not EITHER.search(text) else None


def not_a_citizen(req: RetrievalRequest) -> bool:
    return bool(NOT_CITIZEN.search((req.query_text or "").lower()))


def _applies(v: dict, req: RetrievalRequest) -> bool:
    category = taxpayer_category(req)
    if category:
        if v["categories"] and category not in v["categories"]:
            return False
        if category == "non_resident_individual" and v["rule_key"] == "personal_relief":
            return not not_a_citizen(req)  # s.52(3): a non-resident must be a citizen
    if req.income_types and not set(req.income_types) & set(v["income_types"]):
        return False
    return True


def retrieve(req: RetrievalRequest, data: GraphData | None = None) -> RetrievalOutput:
    started = time.perf_counter()
    data = data or graph()
    day = req.as_of_date
    warnings: list[str] = []

    if req.rule_ids:
        pool = [v for v in data.versions if v["rule_id"] in req.rule_ids]
        matches = {v["rule_key"]: Match(1.0, 1.0, 1.0, None) for v in pool}
    else:
        matches = _rule_matches(req, data)
        pool = [v for v in data.versions if v["rule_key"] in matches and _applies(v, req)]

    results = [_result(v, matches[v["rule_key"]], day, data.guidance.get(v["rule_id"]))
               for v in pool]  # fmt: skip
    results.sort(key=lambda r: (not r.validity.in_force_on_as_of_date,
                                -matches[r.rule_key].relevance, r.rule_key or "",
                                r.validity.valid_from))  # fmt: skip
    shown = (
        results
        if req.include_history
        else [r for r in results if r.validity.in_force_on_as_of_date]
    )
    shown = shown[: req.top_k]
    for rank, r in enumerate(shown, start=1):
        r.rank = rank

    tracked = {v["rule"]["rule_type"] for v in data.versions} | {"tax_rate"}
    if not pool:
        warnings += ["NO_MATCH", "PARTIAL_CORPUS_COVERAGE"]
    elif not any(r.validity.in_force_on_as_of_date for r in results):
        warnings.append("NO_RULE_IN_FORCE_ON_DATE")
        if day < min(v["valid_from"] for v in data.versions):  # before the oldest law held
            warnings.append("AS_OF_DATE_BEFORE_CORPUS")
    if req.rule_types and set(req.rule_types) - tracked:
        warnings.append("PARTIAL_CORPUS_COVERAGE")
    if len(matches) > 1 and not req.rule_ids and not req.rule_types:
        top = sorted((m.relevance for m in matches.values()), reverse=True)
        if top[0] - top[1] < 0.1:
            warnings.append("AMBIGUOUS_QUERY")
    if any(r.validity.in_force_on_as_of_date and r.confidence.level == "low" for r in shown):
        warnings.append("LOW_CONFIDENCE")

    echo = req.model_dump(
        include={"query_text", "income_types", "taxpayer_category", "rule_types", "rule_ids"},
        exclude_unset=True,
    )
    return RetrievalOutput(
        schema_version=SCHEMA_VERSION,
        request_id=req.request_id,
        generated_at=datetime.now(UTC),
        query=QueryEcho(
            **echo, as_of_date=day, top_k=req.top_k, include_history=req.include_history
        ),
        results=shown,
        warnings=list(dict.fromkeys(warnings)),
        metadata=Metadata(
            retrieval_mode="graphrag",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            corpus_version=data.corpus_version,
            embedding_model=(f"{data.vectors.model} (hybrid: dense cosine + TF-IDF term coverage)"
                             if data.vectors else "none (TF-IDF term coverage)"),
            candidates_considered=len(pool),
            confidence_method=CONFIDENCE_METHOD,
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the knowledge graph a question.")
    parser.add_argument("question")
    parser.add_argument("--date", default=date.today().isoformat(), help="as_of_date, YYYY-MM-DD")
    parser.add_argument("--history", action="store_true", help="also show other versions")
    args = parser.parse_args(argv)
    req = RetrievalRequest(schema_version="1.0.0", request_id="cli", query_text=args.question,
                           as_of_date=date.fromisoformat(args.date),
                           include_history=args.history)  # fmt: skip
    out = retrieve(req)
    print(f"Q: {args.question!r} as of {args.date}   ({out.metadata.latency_ms} ms)")
    for r in out.results:
        flag = "IN FORCE" if r.validity.in_force_on_as_of_date else "not in force"
        print(f"\n#{r.rank} {r.rule_id}  [{flag}]  confidence {r.confidence.score} "
              f"({r.confidence.level})")  # fmt: skip
        print(f"   {r.text}")
        print(f"   valid {r.validity.valid_from} .. {r.validity.valid_to or 'now'}  "
              f"status today: {r.validity.status}")  # fmt: skip
        print(f"   source:   {r.source.citation}")
        print(f'   evidence: {r.evidence.chunk_ids[0]}: "{r.evidence.matched_text}"')
    if out.warnings:
        print(f"\nwarnings: {', '.join(out.warnings)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
