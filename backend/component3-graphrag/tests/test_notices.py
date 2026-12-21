"""IRD notices: splitting into items, linking items to rule versions, checking their values."""

from datetime import date

import pytest

from data_collection.notices import notice_items
from evaluation.guidance import evaluate, value_check
from knowledge_graph.guidance import (
    citation,
    explains,
    guidance_rows,
    mentioned_dates,
    which_version,
)

PAGE_1 = """` \n1 \n \nPN/IT/2025-01 \n26.03.2025 \n \nINLAND REVENUE DEPARTMENT
Notice to the Taxpayers
Inland Revenue (Amendment) Act, No. 02 of 2025 has been certified on 20.03.2025 and
important changes are as follows.
1.
Personal Relief
Personal Relief ... (commencing from the Y/A 2025/2026) has been increased to Rs. 1,800,000.
2.
Revision of Income Tax Rates Effective from 01.04.2025
2.1 Tax rates for resident and non - resident individuals
First 1,000,000 6 Next 500,000 18 Next 500,000 24 Next 500,000 30 Balance 36
Amendments to the Inland Revenue Act, No. 24 of 2017"""
PAGE_2 = """` \n2 \n3. Provisions Introduced to the IRA, Discouraging Cash Transactions and
Encouraging Bank and Card Transactions - Section 10 (2A) of the IRA
Payments of Rs. 500,000 or more in cash are not deductible.
4. Registration for Income Tax
Get a TIN.
Commissioner General of Inland Revenue
Illustrations
1. In the case where a resident individual receives only employment income
Mr. A is CFO of company Q."""


@pytest.fixture(scope="module")
def notice():
    n = notice_items([PAGE_1, PAGE_2], "DOC-IRD-PN-IT-2025-01")
    return n | {"title": "IRD Notice to the Taxpayers PN/IT/2025-01", "url": "https://x",
                "registry_date": "2025-03-26"}  # fmt: skip


def test_items_are_split_at_the_numbered_headings(notice):
    assert (notice["reference"], notice["date"]) == ("PN/IT/2025-01", "2025-03-26")
    got = [(i["item"], i["heading"], i["page_start"]) for i in notice["items"]]
    assert got == [
        ("0", None, 1),
        ("1", "Personal Relief", 1),
        ("2", "Revision of Income Tax Rates Effective from 01.04.2025", 1),
        ("3", "Provisions Introduced to the IRA, Discouraging Cash Transactions and "
              "Encouraging Bank and Card Transactions - Section 10 (2A) of the IRA", 2),
        ("4", "Registration for Income Tax", 2),
    ]  # fmt: skip
    two = notice["items"][2]
    assert two["chunk_id"] == "CHUNK-IRD-PN-IT-2025-01-N002"
    assert "2.1 Tax rates" in two["text"] and "Amendments to the" not in two["text"]
    assert "Mr. A" not in notice["items"][-1]["text"]  # worked examples are left out


def test_dates_in_the_ways_notices_write_them():
    text = ("from 01.04.2025; January 1, 2023; 31 December 2019; the 08th Day of May, 2023; "
            "commencing from the Y/A 2025/2026")  # fmt: skip
    assert mentioned_dates(text) == {date(2025, 4, 1), date(2023, 1, 1), date(2019, 12, 31),
                                     date(2023, 5, 8)}  # fmt: skip


def _item(heading, text, item="1"):
    return {"item": item, "heading": heading, "text": text}


def test_an_item_explains_a_rule_only_when_its_heading_is_on_the_topic():
    assert explains(_item("Personal Relief", "has been increased to Rs. 1,800,000")) == [
        "personal_relief"]  # fmt: skip
    assert explains(_item("Calculation of Income Tax Payable", "deduct the personal relief")) == []
    assert explains(_item("Income Tax Rates Applicable to Individuals", "First Rs. 500,000")) == [
        "individual_income_tax_slabs"]  # fmt: skip
    for heading in ("Removal of Concessionary Tax Rates", "Revision of Capital Gain Tax Rates",
                    "Income Tax Rates Applicable to persons other than Individuals"):
        assert explains(_item(heading, "Individuals 15%")) == []
    assert explains(_item("Filing Returns of Income", "employment income fully subject to "
                          "Advance Personal Income Tax (APIT)")) == [
        "employment_withholding_credit"]  # fmt: skip
    assert explains(_item("Prosecution Actions", "annual statements (withholding/APIT returns)")) \
        == []  # fmt: skip
    assert explains(_item(None, "deduction of Withholding Tax (WHT) including PAYE is removed",
                          item="0")) == ["employment_withholding_credit"]  # fmt: skip


VERSIONS = [
    {"rule_id": "R-V1", "rule_key": "personal_relief", "valid_from": date(2018, 4, 1),
     "valid_to": date(2019, 12, 31), "value": 500000, "value_kind": "amount"},
    {"rule_id": "R-V2", "rule_key": "personal_relief", "valid_from": date(2020, 1, 1),
     "valid_to": date(2025, 3, 31), "value": 3000000, "value_kind": "amount"},
    {"rule_id": "R-V3", "rule_key": "personal_relief", "valid_from": date(2025, 4, 1),
     "valid_to": None, "value": 1800000, "value_kind": "amount"},
]  # fmt: skip


def test_the_version_is_the_one_the_item_announces_else_the_one_in_force():
    assert which_version(VERSIONS, date(2025, 3, 26), "from Y/A 2025/2026")["rule_id"] == "R-V3"
    assert which_version(VERSIONS, date(2025, 3, 26), "no date")["rule_id"] == "R-V2"
    assert which_version(VERSIONS[:1], date(2020, 5, 6), "no date")["rule_id"] == "R-V1"
    assert which_version(VERSIONS[:1], date(2021, 5, 6), "no date") is None  # over a year later


def test_values_are_checked_exactly_or_pro_rata():
    assert value_check(VERSIONS[2], "increased to Rs. 1,800,000")[0] == "agrees"
    assert value_check(VERSIONS[1], "Rs. 750,000 for the second period")[0] == (
        "agrees (3/12 of the year)")  # fmt: skip
    assert value_check(VERSIONS[1], "Rs. 3,500,000")[0] == "not stated"
    bands = {"value_kind": "bands", "value": [[0, 1000000, 6.0], [1000000, 1500000, 18.0],
                                              [1500000, None, 36.0]]}  # fmt: skip
    assert value_check(bands, "First 1,000,000 6 Next 500,000 18 Balance 36")[0] == "agrees"
    assert value_check(bands, "First 1,000,000 6 Next 500,000 12 Balance 36")[0] == "not stated"
    credit = {"value_kind": "credit", "value": None}
    assert value_check(credit, "APIT")[0] == "no value"


def test_rows_link_items_and_are_scored_against_the_hand_checked_links(notice):
    rows = guidance_rows([notice], VERSIONS)
    assert [(r["item"], r["rule_id"]) for r in rows] == [("1", "R-V3")]
    assert citation(rows[0]) == ("IRD notice PN/IT/2025-01 of 26.03.2025, item 1 (Personal "
                                 "Relief). Guidance, not law.")  # fmt: skip
    gold = {("DOC-IRD-PN-IT-2025-01", "1", "R-V3"), ("DOC-IRD-PN-IT-2025-01", "2", "S-V4")}
    result = evaluate([notice], VERSIONS, gold)
    assert (result["precision"], result["recall"]) == (1.0, 0.5)
    assert result["missed_links"] == ["DOC-IRD-PN-IT-2025-01/2/S-V4"]
    assert (result["values_checked"], result["values_agree"]) == (1, 1)


def test_answers_carry_the_notice_that_explains_their_version(notice):
    pytest.importorskip("spacy")
    from dataclasses import asdict

    from graph_fixtures import RELIEF_CHUNKS, SLAB_CHUNKS

    from c3_common.contracts import OUTPUT_SCHEMA, contract_errors
    from data_collection.sources import load_registry
    from entity_recognition.extract import extract_entities
    from j26_contracts.retrieval import RetrievalRequest, to_contract_json
    from knowledge_graph.build import graph_rows
    from knowledge_graph.versions import build_versions
    from retrieval_api import graph_backend

    chunks = RELIEF_CHUNKS + SLAB_CHUNKS
    extracted = [c.to_dict() | {"entities": [asdict(e) for e in extract_entities(c.text)]}
                 for c in chunks]  # fmt: skip
    rows = graph_rows(extracted, build_versions(chunks), load_registry().documents, [notice])
    assert {(g["item"], g["rule_id"]) for g in rows["guidance"]} >= {
        ("1", "RULE-PERSONAL_RELIEF-V4")}  # fmt: skip
    data = graph_backend.from_rows(rows)

    def ask(day):
        req = RetrievalRequest(schema_version="1.0.0", request_id="t", query_text="personal relief",
                               as_of_date=date.fromisoformat(day))  # fmt: skip
        out = graph_backend.retrieve(req, data)
        assert contract_errors(to_contract_json(out), OUTPUT_SCHEMA) == []
        return out.results[0]

    now = ask("2025-06-01")
    (g,) = now.guidance
    assert (g.reference, g.item, g.published_date) == ("PN/IT/2025-01", "1", date(2025, 3, 26))
    assert "1,800,000" in g.text and now.values.amount.amount == 1_800_000  # value from the Act
    assert ask("2019-06-01").guidance is None  # no notice explains V1
