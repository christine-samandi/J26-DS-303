"""Link IRD notice items to the rule versions they explain (guidance, not law).

An item explains a rule when its heading is about the rule's topic and its text names the rule
(e.g. heading "Changes in Reliefs" + "Personal Relief"; heading on withholding + "APIT"), or
when it cites the rule's own section ("Section 10 (2A)"). Most items (companies, TIN, courts,
exemptions) explain none of C3's rules and stay unlinked.

Which version: the one that starts on a date the item mentions ("from 01.04.2025",
"Y/A 2025/2026"), else the one in force on the notice's date, else the one that ended most
recently before it (within a year). Hand-checked links: ground_truth/notice_links.csv
(evaluation.guidance scores this linker against them).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september",
     "october", "november", "december"], 1)}  # fmt: skip
_MONTH = r"(january|february|march|april|may|june|july|august|september|october|november|december)"
DATES = [
    (re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b"), lambda m: (m[3], m[2], m[1])),
    (re.compile(rf"\b{_MONTH}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})", re.I),
     lambda m: (m[3], MONTHS[m[1].lower()], m[2])),
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?{_MONTH},?\s+(\d{{4}})", re.I),
     lambda m: (m[3], MONTHS[m[2].lower()], m[1])),
    (re.compile(r"\bY/?A\s*(\d{4})\s*/\s*\d{2,4}", re.I), lambda m: (m[1], 4, 1)),
    (re.compile(r"\byear of assessment\s+(\d{4})\s*/\s*\d{2,4}", re.I), lambda m: (m[1], 4, 1)),
]  # fmt: skip


@dataclass(frozen=True)
class Topic:
    """When an item explains a rule: its heading matches `heading` and its text `text`."""

    heading: str
    text: str
    exclude: str = r"(?!x)x"  # headings that are about something else


RELIEFS = r"relie[fv]"
WITHHOLDING = r"withholding|deduction of|^$"  # "^$": the notice's opening text (item 0)
TOPICS: dict[str, Topic] = {
    "personal_relief": Topic(RELIEFS, r"personal relief"),
    "employment_relief": Topic(RELIEFS, r"employment relief"),
    "rental_relief": Topic(RELIEFS, r"rent relief"),
    "senior_citizen_interest_relief": Topic(RELIEFS, r"senior citizen interest relief"),
    "foreign_currency_service_relief": Topic(RELIEFS, r"foreign service relief"),
    "qualifying_expenditure_relief": Topic(RELIEFS, r"expenditure relief"),
    "solar_panel_relief": Topic(RELIEFS, r"solar"),
    "individual_income_tax_slabs": Topic(r"tax rates", r"individual",
                                         r"other than individuals|capital gain|concessionary"),
    "employment_withholding_credit": Topic(WITHHOLDING, r"\bAPIT\b|\bPAYE\b|advance personal "
                                           r"income tax|section 83A"),
    "rent_withholding": Topic(WITHHOLDING, r"\brent payments?\b|section 84A|\b84A\b"),
    "large_cash_payments": Topic(r".", r"section 10\s*\(2A\)"),
    "repairs_and_improvements": Topic(r"deduction", r"improvement expenditure"),
    "marketing_expenses": Topic(r"deduction", r"marketing and communication"),
    # qualifying payments; giving an asset away is a disposal (s.38), not a qualifying payment
    "charity_donation": Topic(r"qualifying payment|donation", r"charitable institution",
                              r"transfer of assets"),
    "government_donation": Topic(r"qualifying payment|donation", r"government",
                                 r"transfer of assets"),
}  # fmt: skip
# an APIT-only employee files no return: the APIT credit item that is not about withholding
TOPICS["employment_withholding_credit"] = Topic(
    WITHHOLDING + r"|returns? of income", TOPICS["employment_withholding_credit"].text)


def mentioned_dates(text: str) -> set[date]:
    found = set()
    for pattern, parts in DATES:
        for m in pattern.finditer(text):
            try:
                y, mo, d = parts(m)
                found.add(date(int(y), int(mo), int(d)))
            except (ValueError, KeyError):
                pass
    return found


def explains(item: dict) -> list[str]:
    """The rule keys this notice item explains."""
    heading = (item.get("heading") or "").lower()
    full = f"{heading} {item['text']}"  # a heading can carry the subject ("... individuals")
    keys = []
    for key, topic in TOPICS.items():
        if (re.search(topic.heading, heading, re.I) and not re.search(topic.exclude, heading, re.I)
                and re.search(topic.text, full, re.I)):  # fmt: skip
            keys.append(key)
    return keys


def which_version(versions: list[dict], notice_day: date, item_text: str) -> dict | None:
    """The version an item explains (versions of one rule, with date valid_from/valid_to)."""
    days = mentioned_dates(item_text)
    starting = [v for v in versions if v["valid_from"] in days]
    if starting:
        return max(starting, key=lambda v: v["valid_from"])
    in_force = [v for v in versions if v["valid_from"] <= notice_day
                and (v["valid_to"] is None or notice_day <= v["valid_to"])]  # fmt: skip
    if in_force:
        return in_force[0]
    ended = [v for v in versions if v["valid_to"] and v["valid_to"] < notice_day
             and notice_day - v["valid_to"] <= timedelta(days=366)]  # fmt: skip
    return max(ended, key=lambda v: v["valid_to"]) if ended else None


def _day(value) -> date | None:
    if value is None or isinstance(value, date):
        return value
    return date.fromisoformat(value)


def guidance_rows(notices: list[dict], versions: list[dict]) -> list[dict]:
    """One row per (notice item, rule version it explains), ready for the graph."""
    by_key: dict[str, list[dict]] = {}
    for v in versions:
        by_key.setdefault(v["rule_key"], []).append(
            v | {"valid_from": _day(v["valid_from"]), "valid_to": _day(v["valid_to"])})
    rows = []
    for n in notices:
        day = date.fromisoformat(n["date"] or n["registry_date"])
        for item in n["items"]:
            for key in explains(item):
                full = f"{item.get('heading') or ''} {item['text']}"  # "... from 01.04.2025"
                v = which_version(by_key.get(key, []), day, full)
                if v is None:
                    continue
                rows.append({
                    "rule_id": v["rule_id"], "rule_key": key, "chunk_id": item["chunk_id"],
                    "document_id": n["document_id"], "document_title": n["title"],
                    "document_type": n.get("document_type", "notice"),
                    "reference": n["reference"], "published_date": day.isoformat(),
                    "item": item["item"], "heading": item["heading"], "text": item["text"],
                    "page_start": item["page_start"], "url": n.get("url"),
                })  # fmt: skip
    return rows


def citation(row: dict) -> str:
    day = date.fromisoformat(str(row["published_date"]))
    where = f"item {row['item']}" + (f" ({row['heading']})" if row.get("heading") else "")
    if row["item"] == "0":
        where = "opening text"
    return f"IRD notice {row['reference']} of {day:%d.%m.%Y}, {where}. Guidance, not law."
