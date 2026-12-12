"""Provision rules: rules that say WHAT the law allows or requires, read from the sections that
state them (not from the reliefs list or the rate tables).

    python -m knowledge_graph.versions      # prints them with every other rule

Two kinds so far:
- credit: tax already deducted at source counts towards the tax payable (APIT/PAYE on salary).
  There is no fixed amount: it is whatever was deducted, read from the user's document.
- withholding: tax a payer must deduct from a payment (e.g. Advance Income Tax on rent), at a
  rate, sometimes only above a threshold; what was deducted is then a credit, as above.

How a rule is read (no LLM, the same idea as the relief engine):
1. Each rule names the provisions that state it, one per version, in order: e.g. the employer
   withholding credit is s.83(1) (2017), then s.83A(1) (inserted by Act No. 10 of 2021),
   then s.83A(1A) (inserted by Act No. 45 of 2022).
2. For each provision, collect its wording in every Act: the 2017 text, the text that
   inserted it, and every later amendment that substituted words in it ("by the substitution
   for the words “from April 1, 2020 on” of the words “from April 1, 2020, but prior to
   January 1, 2023 on”").
3. Read the period from those words with the Phase 2 extractor (DATE entities: "with effect
   from" / "on or after" start it, "prior to" ends it). A later Act's words override an
   earlier one's. A 2017 provision with no date starts when the Act took effect.
4. Read a rate (and threshold) from the First Schedule item the rule names, also in every Act.
5. Hand the periods to the shared timeline code: versions, SUPERSEDES links, status.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from entity_recognition.chunking import Chunk
from entity_recognition.extract import extract_entities

PRINCIPAL = "DOC-IRA-2017"
_QUOTED = re.compile(r"“(.*?)”", re.S)
# a subsection starts a sentence: "... the Commissioner-General. (2) The obligation"; a
# reference inside a sentence ("subsection (3) of section 84") does not start one
_SUBSECTION = re.compile(r"(?:^|(?<=[.:;\-–]\s)|(?<=[.:;]))\s*\((\d+[A-Z]?)\)\s")


@dataclass(frozen=True)
class Anchor:
    """One version of a provision rule: where its wording lives, and (if any) its rate."""

    section: str  # "83A"
    subsection: str  # "1A"
    also: str = ""  # extra words an amendment must mention to touch this version, as a regex
    rate_item: str = ""  # regex for the First Schedule item with its rate (group "rate")
    summary: str = ""  # plain-language statement of the rule in this version


@dataclass(frozen=True)
class ProvisionSpec:
    rule_key: str
    rule_type: str  # contract RuleType
    title: str
    id_prefix: str
    provision: str  # where the rule lives, for citations
    value_kind: str  # credit | withholding
    anchors: tuple[Anchor, ...]
    credit: str  # the provisions that make the deducted tax a credit
    taxpayer_categories: tuple[str, ...]
    income_types: tuple[str, ...]
    keywords: tuple[str, ...] = ()
    conditions: str = ""


CREDIT = (
    "s.89(2): tax deducted from a payment that is not a final withholding payment is a tax credit"
)
CREDITED = "credited against the {who}'s income tax for the year of assessment."

# plain-language statement of each version ({rate} and {threshold} are read from the Act)
PAYE = ("The employer withholds tax from employment income in the circumstances the "
        "Commissioner-General specifies (PAYE). The tax withheld is "
        + CREDITED.format(who="employee"))
APIT_ON_CONSENT = (
    "The employer deducts Advance Personal Income Tax (APIT) from employment income of an "
    "employee who is a non-resident or non-citizen, or a resident citizen who consents. The "
    "APIT deducted is " + CREDITED.format(who="employee"))
APIT_ALL = (
    "The employer deducts Advance Personal Income Tax (APIT) from employment income of every "
    "employee, as specified by the Commissioner-General. The APIT deducted is "
    + CREDITED.format(who="employee"))
RENT_WHT = ("A person who pays rent to a resident person withholds tax at {rate}% of the rent. "
            "The tax withheld is " + CREDITED.format(who="landlord"))
RENT_AIT_ON_REQUEST = (
    "Advance Income Tax is deducted from rent only if the resident landlord asks the payer to "
    "deduct it, as specified by the Commissioner-General. Any tax deducted is "
    + CREDITED.format(who="landlord"))
RENT_AIT = (
    "A person who pays rent to a resident person deducts Advance Income Tax: 0% where the rent "
    "does not exceed Rs. {threshold:,} a month, and {rate}% of the full amount where it exceeds "
    "Rs. {threshold:,} a month. The tax deducted is " + CREDITED.format(who="landlord"))

RENT_RATE_2017 = r"rent\s+paid\s+to\s+a\s+resident\s+person\s*[–-]\s*(?P<rate>\d+)%"
RENT_RATE_2023 = (
    r"rent\s+payments\s+made\s+to\s+a\s+resident\s+person\s+where\s+the\s+aggregate\s+payment"
    r"\s+(?:exceeds\s+or\s+is\s+equal\s+to|exceeds),?\s+Rs\.?\s*(?P<threshold>[\d,]+)\s+per"
    r"\s+month\s*[–-]\s*(?P<rate>\d+)%"
)

PROVISIONS = {
    "employment_withholding_credit": ProvisionSpec(
        "employment_withholding_credit", "other",
        "Credit for tax deducted from employment income (PAYE / APIT)",
        "RULE-EMPLOYMENT_WITHHOLDING_CREDIT", "sections 83, 83A and 89", "credit",
        (Anchor("83", "1", summary=PAYE),
         Anchor("83A", "1", summary=APIT_ON_CONSENT),
         Anchor("83A", "1A", summary=APIT_ALL)),
        CREDIT + "; s.83A(3) applies the withholding provisions to APIT",
        ("resident_individual", "non_resident_individual"), ("employment",),
        keywords=("apit", "advance personal income tax", "paye", "pay as you earn",
                  "deducted from my salary", "deducted from salary", "deducted by my employer",
                  "withheld from my salary", "employer deducted", "employer deducts"),
    ),
    "rent_withholding": ProvisionSpec(
        "rent_withholding", "tax_rate",
        "Tax deducted from rent (withholding / Advance Income Tax) and its credit",
        "RULE-RENT_WITHHOLDING", "sections 84, 84A and 89; First Schedule, paragraph 10",
        "withholding",
        (Anchor("84", "1", also=r"subparagraph\s+\(i\)\s+of\s+that\s+paragraph",
                rate_item=RENT_RATE_2017, summary=RENT_WHT),
         Anchor("84A", "1", summary=RENT_AIT_ON_REQUEST),
         Anchor("84A", "1A", rate_item=RENT_RATE_2023, summary=RENT_AIT)),
        CREDIT + "; s.84A applies the withholding provisions to Advance Income Tax",
        ("resident_individual",), ("investment",),
        keywords=("tax on rent", "deducted from rent", "deducted from my rent",
                  "deducted from the rent", "withheld from rent", "withholding on rent",
                  "withholding tax on rent", "wht on rent", "advance income tax", "ait on rent",
                  "tenant deducts", "tenant deducted", "rent tax"),
    ),
}  # fmt: skip

@dataclass
class Wording:
    """A provision's words in one Act, and what they say about the period."""

    document_id: str
    chunk_id: str
    text: str  # the words this Act states (whole provision, or the substituted words)
    start: date | None
    end: date | None


def _clean(text: str) -> str:
    return " ".join(text.split())


def _slice(text: str, sub: str) -> str:
    """The text of subsection (sub) inside a quoted section: up to the next subsection."""
    m = next((x for x in _SUBSECTION.finditer(text) if x[1] == sub), None)
    if not m:
        return ""
    nxt = next((x for x in _SUBSECTION.finditer(text, m.end()) if x[1] != sub), None)
    return text[m.start() : nxt.start() if nxt else len(text)]


_DATE_WORDS = re.compile(r"\b(?:with\s+effect\s+from|on\s+or\s+after|prior\s+to|from)\s+", re.I)
_MONTH_DATE = re.compile(r"[A-Z][a-z]+\s+\d{1,2},\s+\d{4}")


def _period(text: str) -> tuple[date | None, date | None]:
    """Start/end from the DATE entities in the words. A margin note printed inside a sentence
    ("with effect from Income Tax April 1, 2020") is skipped: a qualifier binds to the first
    date written after it."""
    start = end = None
    for m in _DATE_WORDS.finditer(text):
        d = _MONTH_DATE.search(text, m.end(), m.end() + 40)
        if not d:
            continue
        found = [e for e in extract_entities(f"{m[0]}{d[0]}") if e.label == "DATE" and e.value]
        if not found:
            continue
        e = found[0]
        if e.qualifier == "prior_to":
            end = date.fromisoformat(e.value)
        else:
            start = date.fromisoformat(e.value)
    return start, end


def _leads(chunks: list[Chunk]) -> dict[tuple[str, str], str]:
    return {(c.document_id, c.section): c.text for c in chunks
            if c.section and c.chunk_id.endswith("-0")}  # fmt: skip


def wordings(chunks: list[Chunk], anchor: Anchor) -> list[Wording]:
    """Every Act's words for the provision, in corpus order."""
    sec, sub = anchor.section, anchor.subsection
    leads = _leads(chunks)
    out = []
    for c in chunks:
        note = c.marginal_note or ""
        if c.document_id == PRINCIPAL:
            if c.section == sec and c.subsection == sub:
                out.append(Wording(c.document_id, c.chunk_id, _clean(c.text), None, None))
            continue
        if re.search(rf"Insertion\s+of\s+new\s+section\s+{sec}\b", note):
            body = _slice(" ".join(_QUOTED.findall(c.text)) or c.text, sub)
            if body:
                out.append(Wording(c.document_id, c.chunk_id, _clean(body), *_period(body)))
            continue
        if not re.search(rf"Amendment\s+of\s+section\s+{sec}\s+of", note):
            continue
        where = f"{leads.get((c.document_id, c.section), '')} {c.text}"
        inserts = [q for q in _QUOTED.findall(c.text) if re.match(rf"\s*\({sub}\)\s", q)]
        if inserts and re.search(r"following\s+new\s+subsection", c.text):
            body = _slice(inserts[0], sub)
            out.append(Wording(c.document_id, c.chunk_id, _clean(body), *_period(body)))
            continue
        if not re.search(rf"\bsubsection\s+\({sub}\)\s+of\s+that\s+section", where):
            continue
        if anchor.also and not re.search(anchor.also, c.text):
            continue
        quotes = _QUOTED.findall(c.text)
        if re.search(r"by\s+the\s+substitution\s+for\s+the\s+words?", c.text) and quotes:
            new = quotes[-1]  # "for the words “old”, of the words “new”"
            out.append(Wording(c.document_id, c.chunk_id, _clean(new), *_period(new)))
    return out


@dataclass
class Reading:
    """What the engine read for one version of a provision rule."""

    anchor: Anchor
    start: date | None
    end: date | None
    wordings: list[Wording]
    rate: float | None = None
    threshold: int | None = None
    rate_chunk_ids: list[str] = field(default_factory=list)
    rate_text: str = ""

    @property
    def primary(self) -> Wording:
        """The wording that created this version (the 2017 text or the insertion)."""
        return self.wordings[0]


def _rate(chunks: list[Chunk], anchor: Anchor, order: dict[str, int]):
    """The rate (and threshold) in the First Schedule item named by the anchor; the latest Act
    that states it wins. Every chunk that states or corrects the item is evidence."""
    if not anchor.rate_item:
        return None, None, [], ""
    pattern = re.compile(anchor.rate_item, re.I | re.S)
    hits = []
    for c in chunks:
        schedule = c.schedule == "FIRST SCHEDULE" and c.document_id == PRINCIPAL
        amends = "first schedule" in (c.marginal_note or "").lower()
        if not (schedule or amends):
            continue
        m = pattern.search(c.text)
        if m:
            hits.append((order.get(c.document_id, 0), c, m))
    if not hits:
        return None, None, [], ""
    rank, c, m = max(hits, key=lambda h: h[0])
    text, evidence = _clean(m[0]), [h[1].chunk_id for h in sorted(hits, key=lambda h: h[0])]
    for c2 in chunks:  # a later Act that corrects words of the item ("exceeds or is equal to")
        if order.get(c2.document_id, 0) <= rank:
            continue
        if "first schedule" not in (c2.marginal_note or "").lower():
            continue
        q = _QUOTED.findall(c2.text)
        if (len(q) >= 2 and re.search(r"paragraph\s+10\b", c2.text)
                and re.search(r"substitution\s+for\s+the\s+words?", c2.text)
                and _clean(q[0]) in text):  # fmt: skip
            text = text.replace(_clean(q[0]), _clean(q[1]).rstrip(","))
            evidence.append(c2.chunk_id)
    threshold = m.groupdict().get("threshold")
    return (
        float(m["rate"]),
        int(threshold.replace(",", "")) if threshold else None,
        evidence,
        text,
    )


def provision_readings(chunks: list[Chunk], order: dict[str, int], start_of_law: date
                       ) -> dict[str, list[Reading]]:  # fmt: skip
    """rule_key -> one Reading per anchor, with its period read from every Act's words."""
    out = {}
    for key, spec in PROVISIONS.items():
        readings = []
        for anchor in spec.anchors:
            ws = sorted(wordings(chunks, anchor), key=lambda w: order.get(w.document_id, 0))
            if not ws:
                continue
            start = next((w.start for w in reversed(ws) if w.start), None)
            end = next((w.end for w in reversed(ws) if w.end), None)
            if start is None and ws[0].document_id == PRINCIPAL:
                start = start_of_law
            rate, threshold, rate_chunks, rate_text = _rate(chunks, anchor, order)
            readings.append(Reading(anchor, start, end, ws, rate, threshold, rate_chunks,
                                    rate_text))  # fmt: skip
        out[key] = readings
    return out


def summary(anchor: Anchor, reading: Reading) -> str:
    return anchor.summary.format(rate=f"{reading.rate:g}" if reading.rate is not None else "",
                                 threshold=reading.threshold or 0)  # fmt: skip


def credit_chunk_ids(chunks: list[Chunk]) -> list[str]:
    """s.89 (credit for non-final withholding tax), evidence for every provision rule."""
    return [c.chunk_id for c in chunks if c.document_id == PRINCIPAL and c.section == "89"]
