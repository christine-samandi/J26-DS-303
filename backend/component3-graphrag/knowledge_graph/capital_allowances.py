"""Capital allowances by asset class (Fourth Schedule), one rule per class.

The 2017 Act lists the classes of depreciable assets (paragraph 1(1)) and the number of years
each is written off over by the straight-line method (paragraph 2(3)): the yearly allowance is
cost / years, so the rate is 100 / years percent. Later Acts add classes to both tables
("by the addition, immediately after Class 5, of the following new Class:- “6 ...”"); such a
class starts on the date the amending Act's Table 'A' gives, else when the Act was certified.

Both are read from the Acts; only the names, plain-language notes and question words are written
here. Class 5 (intangible assets) has no fixed rate: its years are the asset's useful life.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from entity_recognition.chunking import Chunk
from knowledge_graph.provisions import PRINCIPAL, operation_date

SCHEDULE = "FOURTH SCHEDULE"
FOURTH = "Amendment of the Fourth Schedule"
CLASS_TABLE = "the table in subparagraph (1) of paragraph 1 of the Fourth Schedule"
YEARS_TABLE = "the table in subparagraph (3) of paragraph 2 of the Fourth Schedule"
ROAD_VEHICLES = (
    " No allowance is given for a road vehicle unless it is a commercial vehicle (designed to "
    "carry more than half a tonne or more than 13 passengers, or used in a transport or rental "
    "business), a bus or minibus, a goods vehicle, a heavy truck or trailer, or (since Act No. 10 "
    "of 2021) a motor cycle.")  # fmt: skip
NOTES = {  # what a user would call each class, and the road vehicle limit where it applies
    "2": ROAD_VEHICLES,
    "3": ROAD_VEHICLES,
}
KEYWORDS = {
    "1": ("computer", "laptop", "printer", "server", "data handling", "it equipment"),
    "2": ("lorry", "lorries", "truck", "goods vehicle", "van", "bus", "minibus", "trailer",
          "machinery", "excavator", "construction equipment", "earthmoving"),
    "3": ("furniture", "fixtures", "office equipment", "vessel", "boat", "aircraft",
          "motor cycle", "motorcycle", "three wheeler", "tuk"),
    "4": ("building", "buildings", "factory", "warehouse", "shop building", "structure"),
    "5": ("intangible", "software licence", "software license", "patent", "trademark",
          "copyright", "licence"),
    "6": ("milking", "dairy", "milk"),
}  # fmt: skip
CLASS_TITLES = {  # for the rule names; the classes themselves are read from the Act
    "1": "computers and data handling equipment",
    "2": "buses, goods vehicles, construction equipment, trucks, plant and machinery",
    "3": "other depreciable assets (furniture, office equipment, vessels, aircraft, ...)",
    "4": "buildings and structures",
    "5": "intangible assets (not goodwill)",
    "6": "milking machines for local liquid milk products",
}
GENERIC = ("capital allowance", "depreciation", "depreciable", "write off", "written off",
           "wear and tear", "write-off")  # fmt: skip
# a class's words ("van", "building") are everyday words: the question must also be about the
# cost of an asset for the class to be returned
ASSET_COST = GENERIC + ("bought", "buy", "buying", "purchase", "purchased", "cost", "claim",
                        "deduct", "deduction", "allowance", "expense")  # fmt: skip


def rule_key(cls: str) -> str:
    return f"capital_allowance_class_{cls}"


@dataclass
class AssetClass:
    cls: str
    description: str
    years: int | None  # None: the asset's useful life (Class 5)
    years_text: str
    start: date | None  # None: from the start of the Act
    document_id: str
    chunk_id: str  # where the class's years are stated
    evidence: tuple[str, ...]

    @property
    def rate(self) -> float | None:
        return round(100 / self.years, 2) if self.years else None

    @property
    def summary(self) -> str:
        if self.years:
            text = (f"Class {self.cls} depreciable assets ({self.description}) are written off "
                    f"in equal amounts over {self.years} years (straight-line): a capital "
                    f"allowance of {self.rate:g}% of the asset's cost (depreciation basis) a "
                    "year, for an asset owned and used in the business at the end of the "
                    "year.")  # fmt: skip
        else:
            text = (f"Class {self.cls} depreciable assets ({self.description}) are written off "
                    "in equal amounts over the asset's actual useful life, or 20 years where its "
                    "useful life is indefinite (straight-line).")  # fmt: skip
        return (text + " The total allowances for an asset cannot exceed its cost "
                "(s.16(3A), from 1 April 2022)." + NOTES.get(self.cls, ""))  # fmt: skip


def _clean(text: str) -> str:
    return " ".join(text.split())


def _rows(table: str) -> dict[str, str]:
    """'1 computers ... 2 buses ...' -> {'1': 'computers ...', '2': 'buses ...'}."""
    parts = re.split(r"(?:^|\s)([1-9])\s+(?=[A-Za-z\d])", " " + table)
    return {parts[i]: parts[i + 1].strip().rstrip(".;") for i in range(1, len(parts) - 1, 2)}


_NEW_CLASS = re.compile(r"following\s+new\s+Class\s*:?-?\s*[“\"]\s*(\d)\s+(.+?)[”\"]")


def asset_classes(chunks: list[Chunk], certified: dict[str, date] | None = None
                  ) -> list[AssetClass]:  # fmt: skip
    """Every class with its description, years and start date, from all the Acts."""
    sch = [c for c in chunks if c.document_id == PRINCIPAL and c.schedule == SCHEDULE]
    classes_chunk = next((c for c in sch if c.paragraph == "1" and "Class" in c.text
                          and "Depreciable" in c.text), None)  # fmt: skip
    years_chunk = next((c for c in sch if c.paragraph == "2" and "Number of Years" in c.text),
                       None)  # fmt: skip
    if not classes_chunk or not years_chunk:
        return []
    desc = _rows(_clean(classes_chunk.text).split("Depreciable Assets", 1)[1])
    years_text = _rows(_clean(years_chunk.text).split("Number of Years", 1)[1])
    starts: dict[str, tuple[date | None, str, str]] = {}
    for c in chunks:  # classes added by later Acts
        if c.document_id == PRINCIPAL or FOURTH not in (c.marginal_note or ""):
            continue
        text = _clean(c.text)
        for m in _NEW_CLASS.finditer(text):
            cls, words = m[1], m[2].strip().rstrip(".;")
            table = text[: m.start()].rsplit("in the table in", 1)[-1]
            act_section = f"{c.section}({c.subsection})" if c.subsection else c.section
            if table.lstrip().startswith("subparagraph (3)"):  # the years table
                years_text[cls] = words
                start = operation_date(chunks, c.document_id, act_section, YEARS_TABLE)
                if start is None and certified:
                    start = certified.get(c.document_id)
                starts[cls] = (start, c.document_id, c.chunk_id)
            else:
                desc[cls] = words
    out = []
    for cls in sorted(desc, key=int):
        if cls not in years_text:
            continue
        m = re.match(r"(\d+)\.?$", years_text[cls])
        start, doc, cid = starts.get(cls, (None, PRINCIPAL, years_chunk.chunk_id))
        evidence = (cid, years_chunk.chunk_id, classes_chunk.chunk_id)
        out.append(AssetClass(cls, desc[cls], int(m[1]) if m else None, years_text[cls], start,
                              doc, cid, tuple(dict.fromkeys(evidence))))  # fmt: skip
    return out
