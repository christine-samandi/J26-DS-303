"""Qualifying payments an individual can deduct (Fifth Schedule, paragraph 1; section 52).

Section 52(1): the qualifying payments in paragraph 1 of the Fifth Schedule are deducted in
arriving at taxable income. Four can be made by an individual:
- 1(a) a donation in money to an approved charity, up to the lesser of one-third of taxable
  income or a fixed sum (read from the Act); from 1 April 2025 the charity may also be a
  registered social service organisation providing health care (Act No. 11 of 2026, s.40);
- 1(b) a donation to the Government, a local authority, a university, a Government fund...:
  no limit; from 1 April 2025 a donation to the Government or a Government fund that cannot be
  deducted for lack of income is carried forward (new s.52(4), Act No. 11 of 2026, s.5);
- 1(d) a contribution to set up a shop for a woman from a Samurdhi family (from 1 April 2021,
  Act No. 10 of 2021);
- 1(f) spending on producing a film or building or upgrading a cinema, up to one-third of
  taxable income, the rest carried forward (from 1 April 2021, Act No. 10 of 2021).
Paragraphs 1(c) (sums paid by public corporations) and 1(e) (bank mergers) are not for
individuals. Each version's start date and the charity limit are read from the Acts; the plain
words of each summary are written here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime

from entity_recognition.chunking import Chunk
from entity_recognition.extract import words_to_number

PRINCIPAL, A2021, A2026 = "DOC-IRA-2017", "DOC-IRA-AMEND-10-2021", "DOC-IRA-AMEND-11-2026"
CHARITY_LIMIT = re.compile(
    r"in the case of an individual, one-third of the taxable income of "
    r"the individual or Rupees ([a-z\s-]+?), whichever is less", re.I)  # fmt: skip
DATE_PHRASE = re.compile(r"(?:with effect from|on or after|commencing from)\s+"
                         r"([A-Z][a-z]+\s+\d{1,2},\s+\d{4})")  # fmt: skip


@dataclass(frozen=True)
class Reading:
    """Where an Act states a version: its document and phrases the chunk must contain."""

    document_id: str
    must: tuple[str, ...]  # regexes, all in the chunk's text or marginal note
    anchor: str  # the phrase whose start date (nearest "with effect from ...") applies
    provision: str
    summary: str


@dataclass(frozen=True)
class Spec:
    title: str
    item: str
    readings: tuple[Reading, ...]
    keywords: tuple[str, ...]


CHARITY_WHO = ("an approved charitable institution (established for institutionalised care "
               "for the sick or the needy and declared approved by the Minister)")  # fmt: skip
SPECS: dict[str, Spec] = {
    "charity_donation": Spec(
        "Qualifying payment: donation to an approved charity", "1(a)", (
            Reading(PRINCIPAL, (r"approved charitable institution", r"one-third of the taxable "
                                r"income of the individual"),
                    r"approved charitable institution", "Fifth Schedule para 1(a)",
                    f"A donation in money to {CHARITY_WHO} is deducted in arriving at taxable "
                    "income, up to one-third of the individual's taxable income or Rs. {cap}, "
                    "whichever is less."),
            Reading(A2026, (r"item \(i\) of sub-paragraph \(a\) of paragraph 1",
                            r"social service organizations"),
                    r"an institution incorporated", "Fifth Schedule para 1(a)(i), as replaced "
                    "by Act No. 11 of 2026 s.40",
                    f"A donation in money to {CHARITY_WHO}, or (from 1 April 2025) to a "
                    "registered social service organisation providing health care with the "
                    "Government's health or education services, is deducted in arriving at "
                    "taxable income, up to one-third of the individual's taxable income or "
                    "Rs. {cap}, whichever is less."),
        ), ("charity", "charitable", "donation to a charity", "donate to a charity",
            "elders home", "elders' home", "orphanage")),
    "government_donation": Spec(
        "Qualifying payment: donation to the Government or a Government fund", "1(b)", (
            Reading(PRINCIPAL, (r"\(i\) the Government of Sri Lanka", r"\(ii\) a local authority"),
                    r"\(i\) the Government of Sri Lanka", "Fifth Schedule para 1(b)",
                    "A donation in money or otherwise to the Government of Sri Lanka, a local "
                    "authority, a state university, the Buddhist and Pali University, a fund "
                    "established by the Government (or an approved local authority or "
                    "Provincial Council fund), the Sevana Fund, the Api Wenuwen Api Fund or the "
                    "National Kidney Fund is deducted in full in arriving at taxable income."),
            Reading(A2026, (r"items \(i\) and \(v\) of sub-paragraph \(b\) of paragraph 1",
                            r"carried forward"),
                    r"commencing on or after", "s.52(4), inserted by Act No. 11 of 2026 s.5",
                    "A donation in money or otherwise to the Government, a local authority, a "
                    "state university, a Government fund or the other listed funds is deducted "
                    "in full in arriving at taxable income. From the year of assessment "
                    "2025/26, a donation to the Government or a Government fund that cannot be "
                    "deducted because the year's assessable income is too small is carried "
                    "forward and deducted in the following years."),
        ), ("donation to the government", "donate to the government", "government fund",
            "donation to a university", "local authority", "president's fund",
            "kidney fund", "sevana fund", "api wenuwen api")),
    "samurdhi_shop_contribution": Spec(
        "Qualifying payment: contribution to set up a shop for a Samurdhi beneficiary", "1(d)", (
            Reading(A2021, (r"shop for a female individual", r"Samurdhi"),
                    r"contribution made by a resident individual", "Fifth Schedule para 1(d), "
                    "inserted by Act No. 10 of 2021 s.55(1)(b)",
                    "A contribution by a resident individual, in money or otherwise, to "
                    "establish a shop for a woman from a Samurdhi beneficiary family "
                    "(recommended and confirmed by the Department of Samurdhi Development) is "
                    "deducted in arriving at taxable income."),
        ), ("samurdhi", "shop for a woman", "shop for a female")),
    "film_cinema_expenditure": Spec(
        "Qualifying payment: producing a film or building or upgrading a cinema", "1(f)", (
            Reading(A2021, (r"production of a film", r"cinema"),
                    r"expenditure incurred on or after", "Fifth Schedule para 1(f), inserted "
                    "by Act No. 10 of 2021 s.55(1)(b)",
                    "Spending on producing a film (at least Rs. 5 million, promotion included), "
                    "building and equipping a new cinema (up to Rs. 25 million) or upgrading a "
                    "cinema (up to Rs. 10 million) is deducted in arriving at taxable income, "
                    "up to one-third of the year's taxable income; the rest is carried forward "
                    "to the following years under the same limit. Cinemas must be certified by "
                    "the National Film Corporation."),
        ), ("film", "movie", "cinema")),
}  # fmt: skip
# words that ask about these payments without naming one: every payment, or the donations
DONATIONS = ("charity_donation", "government_donation")
GENERIC = {"qualifying payment": tuple(SPECS), "donation": DONATIONS, "donate": DONATIONS}


def _clean(text: str) -> str:
    return " ".join(text.split())


def _find(chunks: list[Chunk], reading: Reading) -> Chunk | None:
    for c in chunks:
        text = f"{c.marginal_note or ''} {_clean(c.text)}"
        if c.document_id == reading.document_id and all(re.search(m, text) for m in reading.must):
            return c
    return None


def start_date(text: str, anchor: str) -> date | None:
    """The 'with effect from / on or after <date>' nearest the anchor phrase (before or after,
    within a sentence or so)."""
    text = _clean(text)
    at = re.search(anchor, text)
    if not at:
        return None
    best = None
    for m in DATE_PHRASE.finditer(text):
        gap = abs(m.start() - at.start())
        if gap <= 250 and (best is None or gap < best[0]):
            best = (gap, m[1])
    return datetime.strptime(best[1], "%B %d, %Y").date() if best else None


@dataclass
class QPVersion:
    key: str
    n: int
    start: date | None  # None: from the start of the Act
    chunk: Chunk
    reading: Reading
    cap: int | None


def readings(chunks: list[Chunk]) -> dict[str, list[QPVersion]]:
    out: dict[str, list[QPVersion]] = {}
    for key, spec in SPECS.items():
        cap = None
        for n, reading in enumerate(spec.readings, 1):
            chunk = _find(chunks, reading)
            if chunk is None:
                break  # a later Act is not in the corpus yet: stop at what is there
            if key == "charity_donation":
                m = CHARITY_LIMIT.search(_clean(chunk.text))
                cap = words_to_number(m[1]) if m else cap
            principal = reading.document_id == PRINCIPAL
            start = None if principal else start_date(chunk.text, reading.anchor)
            out.setdefault(key, []).append(QPVersion(key, n, start, chunk, reading, cap))
    return out
