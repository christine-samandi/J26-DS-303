"""Provision rules: credits for tax deducted at source (PAYE/APIT) and withholding on rent,
rebuilt from the sections that state them in every Act.

The chunks below are the official wording (long lists shortened with "..."). Together they
exercise what these rules need beyond the relief engine: a new section inserted by an
amending Act, a new subsection inserted into it later, words substituted that END a period
("prior to January 1, 2020"), a margin note printed inside a sentence, a cross-reference
("subsection (3) of section 84") that is not a new subsection, and a rate in the First
Schedule that a later Act corrects.
"""

from dataclasses import asdict
from datetime import date

import pytest

pytest.importorskip("spacy")

from graph_fixtures import RELIEF_CHUNKS, SLAB_CHUNKS  # noqa: E402

from c3_common.contracts import OUTPUT_SCHEMA, contract_errors  # noqa: E402
from data_collection.sources import load_registry  # noqa: E402
from entity_recognition.chunking import Chunk  # noqa: E402
from entity_recognition.extract import extract_entities  # noqa: E402
from j26_contracts.retrieval import RetrievalRequest, to_contract_json  # noqa: E402
from knowledge_graph.build import graph_rows  # noqa: E402
from knowledge_graph.provisions import PROVISIONS, _period, _slice  # noqa: E402
from knowledge_graph.versions import build_versions  # noqa: E402
from retrieval_api import graph_backend  # noqa: E402

FIRST = "Amendment of the First Schedule to the principal enactment"


def _p(cid, doc, text, section=None, subsection=None, note=None, schedule=None, paragraph=None):
    seg = cid.replace("CHUNK-", "SEG-").rsplit("-", 1)[0] if section else cid
    kind = "section" if section else "schedule_paragraph"
    return Chunk(cid, doc, seg, kind, section, subsection, schedule, paragraph, 1, None, note,
                 1, 1, text)  # fmt: skip


A2017, A2021, A2022, A2023 = ("DOC-IRA-2017", "DOC-IRA-AMEND-10-2021", "DOC-IRA-AMEND-45-2022",
                              "DOC-IRA-AMEND-04-2023")  # fmt: skip
CHUNKS = [
    _p("CHUNK-IRA-2017-S083-1", A2017,
       "(1) The Commissioner-General may specify the circumstances in which an employer shall "
       "withhold tax from a payment that is to be included in calculating the taxable income of "
       "an employee.", "83", "1", "Withholding by employers."),
    _p("CHUNK-IRA-2017-S084-1", A2017,
       "(1) Subject to subsection (3), a person shall withhold tax at the rate provided for in "
       "paragraph 10 of the First Schedule to this Act where – (a) such person – (i) pays a "
       "dividend, interest, discount, charge, natural resource payment, rent, royalty, premium or "
       "retirement payment or pays amounts as winnings from a lottery, reward, betting or "
       "gambling; or (ii) ...; and (b) the payment or allocation has a source in Sri Lanka.",
       "84", "1", "Withholding from investment returns."),
    _p("CHUNK-IRA-2017-S089-2", A2017,
       "(2) A withholdee shall be entitled to a tax credit in an amount equal to the tax treated "
       "as paid under subsection (1) for the year of assessment in which the payment is derived.",
       "89", "2", "Credit for non-final withholding tax."),
    _p("CHUNK-IRA-2017-SCH1-P010-1", A2017,
       "Withholding tax rates. (1) The rates of tax to be withheld from payments shall be – (a) "
       "... (b) for payments to which section 84(1)(a)(i) applies – (i) in the case of interest or "
       "discount paid to a person ... - 5%; (ii) ...; (iii) in the case of rent paid to a "
       "resident person – 10%; and (iv) in all other cases – 14%;",
       schedule="FIRST SCHEDULE", paragraph="10"),
    _p("CHUNK-IRA-AMEND-10-2021-S026", A2021,
       "Section 83 of the principal enactment is hereby amended in subsection (1) of that "
       "section, by the substitution for the words “shall withhold tax”, of the words and "
       "figures “shall withhold tax prior to January 1, 2020”.",
       "26", None, "Amendment of section 83 of the principal enactment"),
    _p("CHUNK-IRA-AMEND-10-2021-S027", A2021,
       "The following new section is hereby inserted immediately after section 83 of the "
       "principal enactment, and shall have effect as section 83A of that enactment: - “Advance "
       "83A. (1) An employer shall deduct an Personal Advance Personal Income Tax with effect "
       "from Income Tax April 1, 2020 on any payment which falls under section 5 made to his "
       "employee, if such employee - (a) is a non-resident or non-citizen of Sri Lanka; or (b) "
       "is a resident and citizen of Sri Lanka who gives his consent, as specified by the "
       "Commissioner-General. (2) The obligation of an employer to withhold tax under subsection "
       "(1) shall not be reduced or extinguished when – ... (3) The provisions applicable to the "
       "withholding tax under this Act shall, mutatis mutandis, be applicable to the Advance "
       "Personal Income Tax ....”.",
       "27", None, "Insertion of new section 83A in the principal enactment"),
    _p("CHUNK-IRA-AMEND-10-2021-S028-0", A2021,
       "Section 84 of the principal enactment is hereby amended in paragraph (a) of subsection "
       "(1) of that section as follows: -", "28", None,
       "Amendment of section 84 of the principal enactment"),
    _p("CHUNK-IRA-AMEND-10-2021-S028-1", A2021,
       "(1) in subparagraph (i) of that paragraph, by the substitution for the words “retirement "
       "payment or pays amounts as winnings from a lottery, reward, betting or gambling; or” of "
       "the following: - “retirement payment, prior to January 1, 2020; or”;",
       "28", "1", "Amendment of section 84 of the principal enactment"),
    _p("CHUNK-IRA-AMEND-10-2021-S029", A2021,
       "The following new section is hereby inserted immediately after section 84 of the "
       "principal enactment, and shall have effect as section 84A of that enactment: - “Advance "
       "84A. (1) Subject to section 83A and Income Tax subsection (3) of section 84, with effect "
       "from April 1, 2020, the taxpayer who is resident in Sri Lanka may make a request to the "
       "withholding agent to deduct Advance Income Tax from the payment of dividend, interest, "
       "... rent, royalty, premium or similar periodic payment .... (2) The provisions "
       "applicable to the withholding tax under this Act shall, mutatis mutandis, be applicable "
       "to the Advance Income Tax ....”.",
       "29", None, "Insertion of new section 84A in the principal enactment"),
    _p("CHUNK-IRA-AMEND-45-2022-S015-0", A2022,
       "Section 83A of the principal enactment is hereby amended as follows: -", "15", None,
       "Amendment of section 83A of the principal enactment"),
    _p("CHUNK-IRA-AMEND-45-2022-S015-1", A2022,
       "(1) in subsection (1) of that section, by the substitution for the words and figures "
       "“from April 1, 2020 on” of the words and figures “from April 1, 2020, but prior to "
       "January 1, 2023 on”;", "15", "1", "Amendment of section 83A of the principal enactment"),
    _p("CHUNK-IRA-AMEND-45-2022-S015-2", A2022,
       "(2) by the insertion immediately after subsection (1) of that section, of the following "
       "new subsection: - “(1A) An employer shall deduct the Advance Personal Income Tax with "
       "effect from January 1, 2023 on any payment which falls under section 5 made to his "
       "employee, as specified by the Commissioner-General.”; and",
       "15", "2", "Amendment of section 83A of the principal enactment"),
    _p("CHUNK-IRA-AMEND-45-2022-S015-3", A2022,
       "(3) in subsection (2) of that section, by the substitution for the word and figure "
       "“subsection (1)”, of the words and figures “subsection (1) or subsection (1A)”.",
       "15", "3", "Amendment of section 83A of the principal enactment"),
    _p("CHUNK-IRA-AMEND-45-2022-S016-0", A2022,
       "Section 84A of the principal enactment is hereby amended as follows: -", "16", None,
       "Amendment of section 84A of the principal enactment"),
    _p("CHUNK-IRA-AMEND-45-2022-S016-1", A2022,
       "(1) in subsection (1) of that section, by the substitution for the words and figures "
       "“with effect from April 1, 2020, the taxpayer”, of the words and figures “with effect "
       "from April 1, 2020 but prior to January 1, 2023, the taxpayer”; and",
       "16", "1", "Amendment of section 84A of the principal enactment"),
    _p("CHUNK-IRA-AMEND-45-2022-S016-2", A2022,
       "(2) by the insertion immediately after subsection (1) of that section, of the following "
       "new subsection: - “(1A) Subject to section 83A and subsection (3) of section 84, with "
       "effect from January 1, 2023, a person shall deduct Advance Income Tax from the payment of "
       "dividend, interest, discount, charge, natural resource payment, rent, royalty or premium "
       "which has a source in Sri Lanka, at the rate provided in paragraph 10 of the First "
       "Schedule to this Act.”.", "16", "2", "Amendment of section 84A of the principal enactment"),
    _p("CHUNK-IRA-AMEND-45-2022-S033-6", A2022,
       "(6) in subparagraph (1) of paragraph 10 of that Schedule - ... (c) by the addition "
       "immediately after item (c) of that subparagraph, of the following new item:- “(d) for "
       "payments to which section 84A (1A) applies – (i) rent payments made to a resident person "
       "where the aggregate payment does not exceed Rs. 100,000 per month – 0%; (ii) interest or "
       "discount paid – 5%; (iii) rent payments made to a resident person where the aggregate "
       "payment exceeds or is equal to Rs. 100,000 per month – 10% on full amount; (iv) all "
       "other payments except dividend – 14%; and (v) dividend paid-15%.”; and",
       "33", "6", FIRST),
    _p("CHUNK-IRA-AMEND-04-2023-S018-2", A2023,
       "(2) in item (d)(iii) of subparagraph (1) of paragraph 10 of that Schedule, by the "
       "substitution for the words “exceeds or is equal to”, of the word “exceeds,”; and",
       "18", "2", FIRST),
]  # fmt: skip


@pytest.fixture(scope="module")
def versions():
    return build_versions(CHUNKS)


def _summary(vs):
    return [(v.rule_id, v.valid_from.isoformat(), v.valid_to and v.valid_to.isoformat(), v.status,
             v.source_document_id, v.provision_ref) for v in vs]  # fmt: skip


def test_a_margin_note_inside_the_sentence_does_not_hide_the_date():
    assert _period("with effect from Income Tax April 1, 2020 on any payment") == (
        date(2020, 4, 1), None)  # fmt: skip
    assert _period("from April 1, 2020, but prior to January 1, 2023 on") == (
        date(2020, 4, 1), date(2023, 1, 1))  # fmt: skip


def test_a_cross_reference_is_not_the_next_subsection():
    text = CHUNKS[8].text  # 84A: "(1) Subject to ... subsection (3) of section 84, with effect"
    body = _slice(text, "1")
    assert "with effect from April 1, 2020" in body and "(2) The provisions" not in body


def test_employer_withholding_credit_has_three_versions_and_a_gap(versions):
    vs = versions["employment_withholding_credit"]
    assert _summary(vs) == [
        ("RULE-EMPLOYMENT_WITHHOLDING_CREDIT-V1", "2018-04-01", "2019-12-31", "replaced",
         A2017, "s.83(1)"),
        ("RULE-EMPLOYMENT_WITHHOLDING_CREDIT-V2", "2020-04-01", "2022-12-31", "replaced",
         A2021, "s.83A(1)"),
        ("RULE-EMPLOYMENT_WITHHOLDING_CREDIT-V3", "2023-01-01", None, "active",
         A2022, "s.83A(1A)"),
    ]  # fmt: skip
    assert all(v.value_kind == "credit" and v.value is None for v in vs)
    assert all("CHUNK-IRA-2017-S089-2" in v.evidence_chunk_ids for v in vs)  # the credit itself
    assert "consent" in vs[1].summary and "every employee" in vs[2].summary
    # the words that end V2 are evidence too, but V2 is credited to the Act that created it
    assert "CHUNK-IRA-AMEND-45-2022-S015-1" in vs[1].evidence_chunk_ids


def test_rent_withholding_rates_and_threshold_with_the_later_correction(versions):
    vs = versions["rent_withholding"]
    assert [(v.value, v.threshold, v.valid_from.isoformat(),
             v.valid_to and v.valid_to.isoformat()) for v in vs] == [
        (10.0, None, "2018-04-01", "2019-12-31"),
        (None, None, "2020-04-01", "2022-12-31"),  # on request, rate set by the CGIR
        (10.0, 100_000, "2023-01-01", None),
    ]  # fmt: skip
    assert "0% where the rent does not exceed Rs. 100,000 a month" in vs[2].summary
    assert "CHUNK-IRA-AMEND-04-2023-S018-2" in vs[2].evidence_chunk_ids  # "exceeds" correction


@pytest.fixture(scope="module")
def data():
    chunks = RELIEF_CHUNKS + SLAB_CHUNKS + CHUNKS
    extracted = [
        c.to_dict() | {"entities": [asdict(e) for e in extract_entities(c.text)]} for c in chunks
    ]
    rows = graph_rows(extracted, build_versions(chunks), load_registry().documents)
    return graph_backend.from_rows(rows)


def _ask(data, text=None, day="2025-06-01", **kw):
    req = RetrievalRequest(schema_version="1.0.0", request_id="t", query_text=text,
                           as_of_date=date.fromisoformat(day), **kw)  # fmt: skip
    out = graph_backend.retrieve(req, data)
    assert contract_errors(to_contract_json(out), OUTPUT_SCHEMA) == []
    return out


def test_apit_credit_has_no_fixed_value_and_cites_the_inserting_act(data):
    out = _ask(data, "Is the APIT my employer deducts credited against my income tax?")
    (r,) = out.results
    assert r.rule_id == "RULE-EMPLOYMENT_WITHHOLDING_CREDIT-V3" and r.values is None
    assert "(s.83A(1A) of Act No. 24 of 2017)" in r.source.citation
    assert "s.89(2)" in r.text and r.rule_type == "other"


def test_between_paye_and_apit_no_rule_is_in_force(data):
    out = _ask(data, "Was APIT deducted from my salary in February 2020?", day="2020-02-15")
    assert out.results == [] and "NO_RULE_IN_FORCE_ON_DATE" in out.warnings


@pytest.mark.parametrize("day, rate, threshold", [("2025-06-01", 10.0, 100_000),
                                                  ("2019-06-01", 10.0, None)])  # fmt: skip
def test_rent_withholding_values(data, day, rate, threshold):
    r = next(r for r in _ask(data, "What tax is deducted from rent?", day=day).results
             if r.rule_key == "rent_withholding")  # fmt: skip
    assert r.values.rate_percent == rate
    assert (r.values.amount.amount if r.values.amount else None) == threshold
    if threshold:
        assert r.values.amount.period == "month"


def test_component1_rules_request_is_unchanged(data):
    question = "Personal relief and income tax rates for a resident individual's employment income"
    out = _ask(data, question, day="2025-04-01", income_types=["employment"],
               taxpayer_category="resident_individual",
               rule_types=["relief", "tax_slab"])  # fmt: skip
    assert not {r.rule_key for r in out.results} & set(PROVISIONS)


def test_withholding_rules_need_to_be_asked_for(data):
    for question in ("What is the tax on lottery winnings?",
                     "How much income tax does an individual pay in 2026?"):  # fmt: skip
        out = _ask(data, question)
        assert not {r.rule_key for r in out.results} & set(PROVISIONS), question
    by_type = _ask(data, day="2025-06-01", rule_types=["other"])
    assert [r.rule_id for r in by_type.results] == ["RULE-EMPLOYMENT_WITHHOLDING_CREDIT-V3"]


# Business deductions: a limit replaced by later Acts, a subsection deemed in force from a date
# in the Act's Table 'A', and a rule that only exists from the day an Act was certified.
A2026 = "DOC-IRA-AMEND-11-2026"
S14 = "Amendment of section 14 of the principal enactment"
BUSINESS_CHUNKS = [
    _p("CHUNK-IRA-2017-S014-2", A2017,
       "(2) The deductions referred to in subsection (1) granted for a year of assessment with "
       "respect to a depreciable asset of a person – (a) shall not exceed – (i) in the case of "
       "repair or improvement to a Class 4 depreciable asset, five percent of the written down "
       "value of the asset at the end of the previous year (paragraph 4(3) of the Fourth "
       "Schedule); (ii) in all other cases, twenty percent of the written down value of the asset "
       "at the end of the previous year (paragraph 4(3) of the Fourth Schedule); and (b) shall be "
       "allowed in the order in which the expenses are incurred.",
       "14", "2", "Repairs and improvements."),
    _p("CHUNK-IRA-AMEND-10-2021-S001-3", A2021,
       "(3) The provisions of sections referred to in Table ‘A’ set out in this Amendment Act "
       "shall be deemed to have come into operation on April 1, 2021.", "1", "3",
       "Short title and the date of operation"),
    _p("CHUNK-IRA-AMEND-10-2021-S061", A2021,
       "Table ‘A’ (section 1) Column I | Column II Section number of this Act | Section number "
       "of the principal enactment which is amended 6 | 11 7 | 14 8 | 15A 10 | 18", "61", None,
       None),
    _p("CHUNK-IRA-AMEND-10-2021-S007-0", A2021,
       "Section 14 of the principal enactment is hereby amended as follows: -", "7", None, S14),
    _p("CHUNK-IRA-AMEND-10-2021-S007-1", A2021,
       "(1) in subsection (2) of that section- (a) by the substitution for the words and the "
       "figure “The deductions referred to in subsection (1) granted for a year of assessment”, "
       "of the words and figures “The deductions of improvements referred to in subsection (1) "
       "granted for any year of assessment commencing from April 1, 2021”; and (b) in "
       "subparagraph (i) of paragraph (a) of that subsection, by the substitution for the words "
       "“in the case of repair or improvement to”, of the words “in the case of improvement to”;",
       "7", "1", S14),
    _p("CHUNK-IRA-AMEND-45-2022-S001-3", A2022,
       "(3) The provisions of sections referred to in Table ‘A’ shall be deemed to have come into "
       "operation on April 1, 2022.", "1", "3", "Short title and date of operation"),
    _p("CHUNK-IRA-AMEND-45-2022-S005-0", A2022,
       "Section 14 of the principal enactment is hereby amended as follows: -", "5", None, S14),
    _p("CHUNK-IRA-AMEND-45-2022-S005-2", A2022,
       "(2) by the insertion immediately after subsection (3) of that section, of the following "
       "new subsection: - “(4) In the event of the written down value referred to in subsection "
       "(2) is zero for a depreciable asset, notwithstanding the provisions of subsection (2), "
       "the deduction for improvement referred to in subsection (1) shall be deducted in equal "
       "amounts apportioned over- (a) twelve years of assessment, for a Class 4 depreciable "
       "asset; (b) three years of assessment, for other Classes of depreciable assets, commencing "
       "from the year of assessment in which the expenditure was incurred.”.", "5", "2", S14),
    _p("CHUNK-IRA-AMEND-45-2022-S039", A2022,
       "In the event of any inconsistency between the Sinhala and Tamil texts of this Act, the "
       "Sinhala text shall prevail. Table ‘A’ (section 1) Column I | Column II section of this "
       "Act | section of the principal enactment 2 | 5 4 | 12 5 | 14 6 | 16 11 | 66 Table ‘B’ "
       "(section 1) Column I | Column II 3 | 9", "39", None, None),
    _p("CHUNK-IRA-AMEND-04-2023-S002", A2023,
       "Section 10 of the principal enactment is hereby amended by the insertion immediately "
       "after subsection (2) of that section, of the following new subsection: - “(2A) (a) Where "
       "a person pays to another person, on or after the date of commencement of this "
       "(Amendment) Act, a sum of money amounting in the aggregate to Rs. 500,000 or more, in a "
       "day, or in respect of a single transaction, ... otherwise than by way of an account payee "
       "cheque or account payee bank draft or by the use of a credit card, debit card or "
       "electronic payment system through a bank account- (i) any deduction shall not be allowed "
       "in respect of such payments in calculating the first mentioned person’s income; ....”.",
       "2", None, "Amendment of section 10 of the principal enactment"),
]  # fmt: skip


@pytest.fixture(scope="module")
def business_versions():
    return build_versions(CHUNKS + BUSINESS_CHUNKS)


def test_table_a_gives_the_date_a_section_of_an_amending_act_came_into_operation():
    from knowledge_graph.provisions import operation_date

    assert operation_date(BUSINESS_CHUNKS, A2022, "5", "14") == date(2022, 4, 1)
    assert operation_date(BUSINESS_CHUNKS, A2022, "3", "9") is None  # in Table 'B', not 'A'


def test_repairs_limit_has_a_version_for_each_act(business_versions):
    vs = business_versions["repairs_and_improvements"]
    assert _summary(vs) == [
        ("RULE-REPAIRS_IMPROVEMENTS-V1", "2018-04-01", "2021-03-31", "replaced", A2017, "s.14(2)"),
        ("RULE-REPAIRS_IMPROVEMENTS-V2", "2021-04-01", "2022-03-31", "replaced", A2021, "s.14(2)"),
        ("RULE-REPAIRS_IMPROVEMENTS-V3", "2022-04-01", None, "active", A2022, "s.14(4)"),
    ]  # fmt: skip
    assert all(v.value_kind == "condition" and v.threshold is None for v in vs)
    assert "repair or improvement" in vs[0].summary and "5%" in vs[0].summary
    assert "no longer limited" in vs[1].summary and "20%" in vs[1].summary
    assert "over 12 years" in vs[2].summary and "3 years" in vs[2].summary
    assert "CHUNK-IRA-2017-S089-2" not in vs[0].evidence_chunk_ids  # not a credit


def test_large_cash_payments_start_when_the_act_was_certified(business_versions):
    (v,) = business_versions["large_cash_payments"]
    assert (v.valid_from, v.valid_to, v.threshold, v.threshold_period) == (
        date(2023, 5, 8), None, 500_000, "one_off")  # fmt: skip
    assert v.provision_ref == "s.10(2A)" and "Rs. 500,000 or more" in v.summary


@pytest.fixture(scope="module")
def business_data():
    chunks = RELIEF_CHUNKS + SLAB_CHUNKS + CHUNKS + BUSINESS_CHUNKS
    extracted = [
        c.to_dict() | {"entities": [asdict(e) for e in extract_entities(c.text)]} for c in chunks
    ]
    rows = graph_rows(extracted, build_versions(chunks), load_registry().documents)
    return graph_backend.from_rows(rows)


def test_cash_payment_rule_carries_its_threshold_and_is_not_in_force_before_2023(business_data):
    question = "Can I deduct a large payment to a supplier that I paid in cash?"
    (r,) = [r for r in _ask(business_data, question).results if r.rule_key in PROVISIONS]
    assert r.rule_key == "large_cash_payments" and r.rule_type == "deduction"
    assert (r.values.amount.amount, r.values.amount.period) == (500_000, "one_off")
    assert "(s.10(2A) of Act No. 24 of 2017)" in r.source.citation
    early = _ask(business_data, question, day="2022-06-01")
    assert not {r.rule_key for r in early.results} & set(PROVISIONS)


def test_deduction_rules_by_type_leave_reliefs_and_other_types_alone(business_data):
    out = _ask(business_data, rule_types=["deduction"], top_k=20)
    assert {r.rule_key for r in out.results} == {"large_cash_payments",
                                                 "repairs_and_improvements"}  # fmt: skip
    improvements = next(r for r in out.results if r.rule_key == "repairs_and_improvements")
    assert improvements.values is None and improvements.rule_id.endswith("-V3")
    other = _ask(business_data, rule_types=["other"])
    assert [r.rule_id for r in other.results] == ["RULE-EMPLOYMENT_WITHHOLDING_CREDIT-V3"]
    c1 = _ask(business_data, "Personal relief and income tax rates", rule_types=["relief",
              "tax_slab"])  # fmt: skip
    assert not {r.rule_key for r in c1.results} & set(PROVISIONS)
