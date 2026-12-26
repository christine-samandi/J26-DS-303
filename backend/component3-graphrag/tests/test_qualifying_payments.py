"""Qualifying payments (Fifth Schedule para 1, s.52): each version's start date and the
charity limit are read from the Acts' own words, and donation questions find the right rule.
The chunks below are the real Act text (2017 Act, Acts No. 10 of 2021 and No. 11 of 2026)."""

from dataclasses import asdict
from datetime import date

import pytest

pytest.importorskip("spacy")

from c3_common.contracts import OUTPUT_SCHEMA, contract_errors  # noqa: E402
from data_collection.sources import load_registry  # noqa: E402
from entity_recognition.chunking import Chunk  # noqa: E402
from entity_recognition.extract import extract_entities  # noqa: E402
from j26_contracts.retrieval import RetrievalRequest, to_contract_json  # noqa: E402
from knowledge_graph.build import graph_rows  # noqa: E402
from knowledge_graph.qualifying_payments import readings, start_date  # noqa: E402
from knowledge_graph.versions import build_versions  # noqa: E402
from retrieval_api import graph_backend  # noqa: E402


def _c(cid, doc, kind, section, subsection, schedule, paragraph, note, text):
    return Chunk(cid, doc, cid, kind, section, subsection, schedule, paragraph, 1, None, note, 1,
                 1, text)  # fmt: skip


CHUNKS = [
    _c('CHUNK-IRA-2017-SCH5-P001-P1', 'DOC-IRA-2017', 'schedule_paragraph', None, None,
       'FIFTH SCHEDULE', '1', None,
       (
        "The qualifying payments referred to in section 52 shall be as follows: (a) a donation "
        "made by an individual or entity in money to an approved charitable institution that is: "
        "(i) a charitable institution established for the provision of institutionalized care for"
        " the sick or the needy; and (ii) declared by the Minister as an approved charitable "
        "institution for the purposes of this sub-paragraph, subject to a maximum of \u2013 "
        "(iia) in "
        "the case of an individual, one-third of the taxable income of the individual or Rupees "
        "seventy five thousand, whichever is less; (iib) in the case of an entity, one-fifth of "
        "the taxable income of the entity or Rupees five hundred thousand, whichever is less; (b)"
        " a donation made by an individual or entity in money or otherwise to the following:- (i)"
        " the Government of Sri Lanka; (ii) a local authority; (iii) any Higher Education "
        "Institution established or deemed to be established under the Universities Act, No. 16 "
        "of 1978; (iv) the Buddhist and Pali University of Sri Lanka or any Higher Educational "
        "Institution established by or under the Buddhist and Pali University of Sri Lanka Act, "
        "No. 74 of 1981; (v) a fund established by the Government of Sri Lanka; (vi) a fund "
        "established by a local authority and approved by the Minister; (vii) the Sevana Fund "
        "created and administered by the National Housing Development Authority established by "
        "the National Housing Development Authority Act, No. 17 of 1979; (viii) a fund "
        "established by a Provincial Council and approved by the Minister; (ix) the Api Wenuwen "
        "Api Fund established by the Api Wenuwen Api Fund Act, No. 6 of 2008; (x) National Kidney"
        " Fund established under the National Kidney Foundation of Sri Lanka (Incorporation) Act,"
        " No. 34 of 2006;"
       )),
    _c('CHUNK-IRA-AMEND-10-2021-S055-1-P1', 'DOC-IRA-AMEND-10-2021', 'section', '55', '1',
       None, None, 'Amendment of the Fifth Schedule to the principal enactment',
       (
        "(1) in paragraph 1 of that Schedule- (a) in subparagraph (c) of that paragraph, by the "
        "substitution for the words \u201cprofits remitted to the President\u2019s "
        "Fund\u201d, of the "
        "words \u201cany"
        " sum paid to the Consolidated Fund or to the President\u2019s Fund\u201d; (b) by the "
        "insertion "
        "immediately after subparagraph (c) of that paragraph, of the following new "
        "subparagraphs: - \u201c(d) with effect from April 1, 2021, contribution made by a "
        "resident "
        "individual in money or otherwise to establish a shop for a female individual who is from"
        " a Samurdhi beneficiary family as recommended and confirmed by the Department of "
        "Samurdhi Development; (e) with effect from April 1, 2021, expenditure incurred by any "
        "financial institution by way of cost of acquisition or merger of any other financial "
        "institution where such cost is ascertained by considering all the facts on case-by-case "
        "basis and as confirmed by the Central Bank of Sri Lanka. Such deductible expenditure "
        "shall be apportioned in equal amounts over a period of three years of assessment and be "
        "deductible from the assessable income of that financial institution in each such year of"
        " assessment commencing from the year of assessment where the expenditure is incurred: "
        "Provided however, any amount which was not deducted during the three years period, by "
        "reason of the total assessable income in a year has not exceeded the above permitted "
        "deduction, shall be deducted in the year of assessment immediately after the three years"
        " period and so on; (f) expenditure incurred on or after April 1, 2021, by any person- "
        "(i) in the production of a film at a cost of (including promotional expenditure of such "
        "film) not less than five million rupees; (ii) in the construction and equipping of a new"
        " cinema at a cost of not exceeding twentyfive million rupees;"
       )),
    _c('CHUNK-IRA-AMEND-11-2026-S005', 'DOC-IRA-AMEND-11-2026', 'section', '5', None,
       None, None, 'Amendment of section 52 of the principal enactment',
       (
        "Section 52 of the principal enactment is hereby amended by the addition immediately "
        "after subsection (3) of that section, of the following new subsection: - \u201c(4) "
        "Where the "
        "deduction of any qualifying payment referred to in items (i) and (v) of sub-paragraph "
        "(b) of paragraph 1 of the Fifth Schedule, in terms of subsection (1) of this section, is"
        " not possible, for any year of assessment commencing on or after April 1, 2025, due to "
        "the reason that the total assessable income in the relevant year of assessment does not "
        "exceed the amount of the qualifying payment which shall be deducted in arriving at the "
        "taxable income of an individual or an entity, such amount of the qualifying payment "
        "which is not possible to be deducted in the relevant year of assessment shall be carried"
        " forward and deducted from the assessable income of the individual or entity of the year"
        " of assessment immediately succeeding the relevant year of assessment or from the "
        "assessable income of any consecutive year succeeding.\u201d."
       )),
    _c('CHUNK-IRA-AMEND-11-2026-S040', 'DOC-IRA-AMEND-11-2026', 'section', '40', None,
       None, None, 'Amendment of the Fifth Schedule to the principal enactment',
       (
        "The Fifth Schedule to the principal enactment is hereby amended by the repeal of item "
        "(i) of sub-paragraph (a) of paragraph 1 of that Schedule and the substitution therefor, "
        "of the following item: - \u201c(i) A. a charitable institution established for the "
        "provision "
        "of institutionalized care for the sick or the needy; or B. on or after April 1, 2025, an"
        " institution incorporated, or registered under any law in force for the registration of "
        "social service organizations that provide healthcare facilities in collaboration with "
        "healthcare or education services of the Government; and\u201d."
       )),
]  # fmt: skip


def test_start_dates_and_the_charity_limit_are_read_from_the_acts():
    got = {k: [(v.n, v.start, v.chunk.document_id, v.cap) for v in vs]
           for k, vs in readings(CHUNKS).items()}  # fmt: skip
    assert got == {
        "charity_donation": [(1, None, "DOC-IRA-2017", 75000),
                             (2, date(2025, 4, 1), "DOC-IRA-AMEND-11-2026", 75000)],
        "government_donation": [(1, None, "DOC-IRA-2017", None),
                                (2, date(2025, 4, 1), "DOC-IRA-AMEND-11-2026", None)],
        "samurdhi_shop_contribution": [(1, date(2021, 4, 1), "DOC-IRA-AMEND-10-2021", None)],
        "film_cinema_expenditure": [(1, date(2021, 4, 1), "DOC-IRA-AMEND-10-2021", None)],
    }  # fmt: skip


def test_the_nearest_date_phrase_is_the_one_that_applies():
    text = ("(d) with effect from April 1, 2021, a shop ... "
            "(f) expenditure incurred on or after May 1, 2022")
    assert start_date(text, r"a shop") == date(2021, 4, 1)
    assert start_date(text, r"expenditure incurred") == date(2022, 5, 1)
    assert start_date("no date here", r"no date") is None


def test_versions_are_chained_with_no_gap():
    v1, v2 = build_versions(CHUNKS)["charity_donation"]
    assert (v1.valid_from, v1.valid_to, v1.status) == (date(2018, 4, 1), date(2025, 3, 31),
                                                       "replaced")  # fmt: skip
    assert (v2.valid_from, v2.valid_to, v2.status) == (date(2025, 4, 1), None, "active")
    assert v1.superseded_by == v2.rule_id and v2.supersedes == v1.rule_id
    assert v1.value_kind == "cap" and v1.value == 75000 and "Rs. 75,000" in v1.summary


@pytest.fixture(scope="module")
def data():
    extracted = [
        c.to_dict() | {"entities": [asdict(e) for e in extract_entities(c.text)]} for c in CHUNKS
    ]
    rows = graph_rows(extracted, build_versions(CHUNKS), load_registry().documents)
    return graph_backend.from_rows(rows)


def _ask(data, text, day="2025-06-01", **kw):
    req = RetrievalRequest(schema_version="1.0.0", request_id="t", query_text=text,
                           as_of_date=date.fromisoformat(day), top_k=20, **kw)  # fmt: skip
    out = graph_backend.retrieve(req, data)
    assert contract_errors(to_contract_json(out), OUTPUT_SCHEMA) == []
    return out


def test_a_charity_donation_returns_its_limit_for_the_date(data):
    (r,) = _ask(data, "I donated to a charitable institution. How much can I deduct?").results
    assert r.rule_id == "RULE-CHARITY_DONATION-V2" and r.rule_type == "deduction"
    assert r.values.cap.amount == 75000 and "social service" in r.text
    (r,) = _ask(data, "Donation to an approved charity", day="2023-06-01").results
    assert r.rule_id == "RULE-CHARITY_DONATION-V1"


def test_a_government_fund_donation_can_be_carried_forward_from_2025(data):
    q = "My donation to a Government fund was more than my income. Can I carry it forward?"
    (r,) = _ask(data, q).results
    assert r.rule_id == "RULE-GOVERNMENT_DONATION-V2" and "carried forward" in r.text
    (r,) = _ask(data, q, day="2024-06-01").results
    assert r.rule_id == "RULE-GOVERNMENT_DONATION-V1" and "carried" not in r.text


def test_a_payment_added_in_2021_is_not_in_force_before(data):
    q = "Can I deduct the cost of setting up a shop for a Samurdhi family?"
    early = _ask(data, q, day="2020-06-01")
    assert early.results == [] and "NO_RULE_IN_FORCE_ON_DATE" in early.warnings
    (r,) = _ask(data, q).results
    assert r.rule_key == "samurdhi_shop_contribution"


def test_donations_in_general_return_both_kinds_and_other_gifts_do_not(data):
    keys = {r.rule_key for r in _ask(data, "Are donations tax deductible?").results}
    assert keys == {"charity_donation", "government_donation"}
    assert _ask(data, "Is my monthly church offering tax deductible?").results == []
    assert len(_ask(data, None, rule_types=["deduction"]).results) == 4
