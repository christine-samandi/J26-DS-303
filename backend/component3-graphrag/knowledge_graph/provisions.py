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
    # only the words of these Acts create this version (a later Act that rewrites the same
    # subsection starts a NEW version, e.g. s.14(2) in 2017 and as amended in 2021)
    documents: tuple[str, ...] = ()
    # numbers read from the provision's words in every Act: (name, regex with group "n");
    # "threshold" becomes the rule's threshold, the rest fill the summary
    facts: tuple[tuple[str, str], ...] = ()
    threshold_period: str = "month"  # contract Period of the threshold


@dataclass(frozen=True)
class ProvisionSpec:
    rule_key: str
    rule_type: str  # contract RuleType
    title: str
    id_prefix: str
    provision: str  # where the rule lives, for citations
    value_kind: str  # credit | withholding | condition
    anchors: tuple[Anchor, ...]
    credit: str  # the legal basis (for credits: the provisions that make the tax a credit)
    taxpayer_categories: tuple[str, ...]
    income_types: tuple[str, ...]
    keywords: tuple[str, ...] = ()
    conditions: str = ""
    evidence_sections: tuple[str, ...] = ()  # other 2017 sections the rule relies on (s.10)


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
# --- business income (individuals): what can be deducted --------------------------------------

LEGAL_DEDUCTION = "s.11 (main deduction) and s.10 (deductions never allowed)"
BUSINESS_EXPENSES = (
    "In calculating income from a business or investment, expenses incurred during the year in "
    "producing that income are deducted. An expense of a capital nature (one that secures a "
    "benefit lasting longer than twelve months) is not, and nothing listed in s.10 may be "
    "deducted, for example domestic expenses, income tax, fines and penalties for breaking the "
    "law, and entertainment.")
CASH_PAYMENTS = (
    "A payment of Rs. {threshold:,} or more in a day, for one transaction, or for a series of "
    "transactions for one event, made otherwise than by account payee cheque or bank draft, a "
    "credit or debit card, an electronic payment through a bank account or a cash deposit into "
    "the payee's bank account, cannot be deducted and is not part of the cost of an asset. "
    "Payments to or by the Government or a bank or financial institution are not affected.")
REPAIRS_2017 = (
    "Expenses for the repair or improvement of a depreciable asset used in the business are "
    "deducted even if they are capital in nature, up to {class4}% of the asset's written down "
    "value at the end of the previous year for a Class 4 asset and {other}% for other assets. "
    "Any excess is added to the asset's depreciation basis.")
REPAIRS_2021 = (
    "From the year of assessment starting on 1 April 2021 the limit applies only to "
    "improvements (additions or alterations that enhance an asset's value, not repair or "
    "maintenance): an improvement to a depreciable asset used in the business is deducted even "
    "if capital in nature, up to {class4}% of its written down value at the end of the previous "
    "year for a Class 4 asset and {other}% for other assets; any excess is added to the asset's "
    "depreciation basis. Repair and maintenance is no longer limited by this section.")
REPAIRS_2022 = REPAIRS_2021 + (
    " Where the written down value is zero, an improvement is deducted in equal amounts over "
    "{class4_years} years of assessment for a Class 4 asset and {other_years} years for other "
    "assets, starting with the year it was incurred.")
MARKETING = (
    "Marketing and communication expenses incurred in producing business income during the "
    "year are deducted even if they are capital in nature: market research, marketing and "
    "advertising campaigns produced in Sri Lanka, advertising in mainstream or social media, "
    "product launches and point-of-sale material.")
LOSSES = (
    "In calculating business income, an unrelieved loss of the same year from any other "
    "business, and an unrelieved loss of any of the previous {years} years of assessment, are "
    "deducted. A loss that, had it been a profit, would have been taxed at a reduced rate or "
    "exempt can only be set against income taxed at the same or a lower reduced rate, or against "
    "exempt amounts.")
CAPITAL_ALLOWANCES = (
    "Capital allowances for depreciable assets owned and used in the business at the end of the "
    "year are deducted, calculated under the Fourth Schedule; a balancing allowance is deducted "
    "when such an asset is realised. The allowances for a year must be taken in that year.")
CAPITAL_ALLOWANCES_2022 = CAPITAL_ALLOWANCES + (
    " The total capital allowances for an asset can never exceed its cost.")

PCT = r"(?P<n>\w+)\s+per\s?cent"
INDIVIDUALS = ("resident_individual", "non_resident_individual")
A2021, A2022 = "DOC-IRA-AMEND-10-2021", "DOC-IRA-AMEND-45-2022"

PROVISIONS |= {
    "business_expenses": ProvisionSpec(
        "business_expenses", "deduction", "Business and investment expenses (main deduction)",
        "RULE-BUSINESS_EXPENSES", "sections 10 and 11", "condition",
        (Anchor("11", "1", summary=BUSINESS_EXPENSES),),
        LEGAL_DEDUCTION, INDIVIDUALS, ("business", "investment"), evidence_sections=("10",),
        keywords=("business expense", "deductible expense", "allowable expense",
                  "deduct my expenses", "deduct expenses", "self-employed", "self employed",
                  "self-employment", "self employment", "expenses of my business",
                  "my business expenses", "business deduction"),
    ),
    "large_cash_payments": ProvisionSpec(
        "large_cash_payments", "deduction", "Large cash payments are not deductible",
        "RULE-LARGE_CASH_PAYMENTS", "section 10(2A)", "condition",
        (Anchor("10", "2A", facts=(("threshold", r"Rs\.?\s*(?P<n>[\d,]+)\s+or\s+more"),),
                threshold_period="one_off", summary=CASH_PAYMENTS),),
        "s.10(2A), inserted by Act No. 4 of 2023 and amended by Act No. 11 of 2026",
        INDIVIDUALS, ("business", "investment"),
        keywords=("cash payment", "paid in cash", "pay in cash", "paying cash", "cash purchase"),
    ),
    "repairs_and_improvements": ProvisionSpec(
        "repairs_and_improvements", "deduction", "Repairs and improvements to business assets",
        "RULE-REPAIRS_IMPROVEMENTS", "section 14", "condition",
        (Anchor("14", "2", documents=(PRINCIPAL,), summary=REPAIRS_2017,
                facts=(("class4", r"Class\s+4\s+depreciable\s+asset,\s*" + PCT),
                       ("other", r"all\s+other\s+cases,\s*" + PCT))),
         Anchor("14", "2", documents=(A2021,), summary=REPAIRS_2021,
                facts=(("class4", r"Class\s+4\s+depreciable\s+asset,\s*" + PCT),
                       ("other", r"all\s+other\s+cases,\s*" + PCT))),
         Anchor("14", "4", documents=(A2022,), summary=REPAIRS_2022,
                facts=(("class4", r"Class\s+4\s+depreciable\s+asset,\s*" + PCT),
                       ("other", r"all\s+other\s+cases,\s*" + PCT),
                       ("class4_years", r"\(a\)\s*(?P<n>\w+)\s+years\s+of\s+assessment,\s+"
                                        r"for\s+a\s+Class\s+4"),
                       ("other_years", r"\(b\)\s*(?P<n>\w+)\s+years\s+of\s+assessment,\s+"
                                       r"for\s+other"))),
         ),
        "s.14 (and s.11(1))", INDIVIDUALS, ("business",), evidence_sections=("14",),
        keywords=("repair", "improvement", "renovation", "renovate", "maintenance of"),
    ),
    "marketing_expenses": ProvisionSpec(
        "marketing_expenses", "deduction", "Marketing and communication expenses",
        "RULE-MARKETING_EXPENSES", "section 15A", "condition",
        (Anchor("15A", "1", summary=MARKETING),),
        "s.15A, inserted by Act No. 10 of 2021", INDIVIDUALS, ("business",),
        keywords=("marketing", "advertising", "advertisement", "market research", "promotion"),
    ),
    "business_losses": ProvisionSpec(
        "business_losses", "deduction", "Business losses carried forward",
        "RULE-BUSINESS_LOSSES", "section 19", "condition",
        (Anchor("19", "1", facts=(("years", r"previous\s+(?P<n>\w+)\s+years"),),
                summary=LOSSES),),
        "s.19(1)-(3)", INDIVIDUALS, ("business", "investment"),
        keywords=("loss", "carry forward", "carried forward", "brought forward",
                  "unrelieved loss"),
    ),
    "capital_allowances": ProvisionSpec(
        "capital_allowances", "deduction", "Capital allowances on business assets",
        "RULE-CAPITAL_ALLOWANCES", "section 16; Fourth Schedule", "condition",
        (Anchor("16", "1", summary=CAPITAL_ALLOWANCES),
         Anchor("16", "3A", documents=(A2022,), summary=CAPITAL_ALLOWANCES_2022)),
        "s.16 and the Fourth Schedule (rates by asset class not yet modelled)", INDIVIDUALS,
        ("business",),
        keywords=("capital allowance", "depreciation", "depreciable", "wear and tear",
                  "balancing allowance"),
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
    facts: dict[str, int] = field(default_factory=dict)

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


def operation_date(chunks: list[Chunk], document_id: str, act_section: str | None,
                   principal_section: str) -> date | None:  # fmt: skip
    """When an amending Act's section came into operation: a dated row of its commencement
    table ("8 | 19 | 01.04.2018"), else the date its Table 'A' / 'B' is deemed to come into
    operation if the section is listed there ("5 | 14"), else None (the certified date)."""
    if not act_section:
        return None
    whole = " ".join(c.text for c in chunks if c.document_id == document_id)
    sec, prin = re.escape(act_section), re.escape(principal_section)
    row = rf"(?<![\d(.]){sec}(?:\([\da-z]+\))*(?:\s+and\s+\(\d+\))?\s*\|\s*{prin}\b[^|]*?\|\s*"
    m = re.search(row + r"(\d{2})\.(\d{2})\.(\d{4})", whole)
    if m:
        return date(int(m[3]), int(m[2]), int(m[1]))
    for name in ("A", "B"):
        a = whole.find(f"Table ‘{name}’ (section 1)")
        if a < 0:
            continue
        b = whole.find("Table ‘", a + 10)
        table = whole[a : b if b > 0 else len(whole)]
        if not re.search(rf"(?<![\d(.]){sec}(?:\([\da-z]+\))*\s*\|\s*{prin}\b", table):
            continue
        deemed = re.search(
            rf"Table\s+‘{name}’[^.]*?deemed\s+to\s+have\s+come\s+into\s+operation\s+on\s+"
            r"([A-Z][a-z]+\s+\d{1,2},\s+\d{4})", whole)  # fmt: skip
        if deemed:
            found = [e for e in extract_entities(f"on or after {deemed[1]}") if e.label == "DATE"]
            if found:
                return date.fromisoformat(found[0].value)
    return None


def _number(text: str) -> int:
    from entity_recognition.extract import words_to_number

    text = text.replace(",", "")
    return int(text) if text.isdigit() else words_to_number(text.lower())


def provision_readings(chunks: list[Chunk], order: dict[str, int], start_of_law: date
                       ) -> dict[str, list[Reading]]:  # fmt: skip
    """rule_key -> one Reading per anchor, with its period read from every Act's words."""
    from data_collection.sources import load_registry

    certified = {d.document_id: d.certified_date for d in load_registry().documents}
    by_id = {c.chunk_id: c for c in chunks}
    out = {}
    for key, spec in PROVISIONS.items():
        readings = []
        for anchor in spec.anchors:
            every = sorted(wordings(chunks, anchor), key=lambda w: order.get(w.document_id, 0))
            ws = [w for w in every if not anchor.documents or w.document_id in anchor.documents]
            if not ws:
                continue
            start = next((w.start for w in reversed(ws) if w.start), None)
            end = next((w.end for w in reversed(ws) if w.end), None)
            if start is None and ws[0].document_id == PRINCIPAL:
                start = start_of_law
            elif start is None:  # an amending Act's words with no date of their own
                first = ws[0]
                start = operation_date(chunks, first.document_id,
                                       by_id[first.chunk_id].section, anchor.section
                                       ) or certified.get(first.document_id)  # fmt: skip
            rate, threshold, rate_chunks, rate_text = _rate(chunks, anchor, order)
            text = " ".join([w.text for w in every] + [  # and the section's 2017 words
                c.text for c in chunks if c.document_id == PRINCIPAL and c.section == anchor.section
            ])  # fmt: skip
            facts = {}
            for name, pattern in anchor.facts:
                m = re.search(pattern, text, re.I | re.S)
                if m:
                    facts[name] = _number(m["n"])
            threshold = facts.pop("threshold", threshold)
            readings.append(Reading(anchor, start, end, ws, rate, threshold, rate_chunks,
                                    rate_text, facts))  # fmt: skip
        out[key] = readings
    return out


def summary(anchor: Anchor, reading: Reading) -> str:
    return anchor.summary.format(rate=f"{reading.rate:g}" if reading.rate is not None else "",
                                 threshold=reading.threshold or 0, **reading.facts)  # fmt: skip


def section_chunk_ids(chunks: list[Chunk], sections: tuple[str, ...]) -> list[str]:
    """2017 chunks of the sections a rule relies on (evidence)."""
    return [c.chunk_id for c in chunks if c.document_id == PRINCIPAL and c.section in sections]


def credit_chunk_ids(chunks: list[Chunk]) -> list[str]:
    """s.89 (credit for non-final withholding tax), evidence for every provision rule."""
    return [c.chunk_id for c in chunks if c.document_id == PRINCIPAL and c.section == "89"]
