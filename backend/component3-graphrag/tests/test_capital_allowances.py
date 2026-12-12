"""Capital allowances by asset class: classes and years read from the Fourth Schedule, a class
added by a later Act from the date its Table 'A' gives, and one rule (with a rate) per class."""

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
from knowledge_graph.capital_allowances import asset_classes  # noqa: E402
from knowledge_graph.versions import build_versions  # noqa: E402
from retrieval_api import graph_backend  # noqa: E402

A2017, A2021 = "DOC-IRA-2017", "DOC-IRA-AMEND-10-2021"
NOTE = "Amendment of the Fourth Schedule to the principal enactment"


def _c(cid, doc, text, section=None, subsection=None, note=None, paragraph=None):
    kind = "section" if section else "schedule_paragraph"
    schedule = None if section or doc != A2017 else "FOURTH SCHEDULE"
    return Chunk(cid, doc, cid, kind, section, subsection, schedule, paragraph, 1, None, note, 1,
                 1, text)  # fmt: skip


CHUNKS = [
    _c("CHUNK-IRA-2017-SCH4-P001-1", A2017,
       "(1) The types and classification of depreciable assets shall be as follows: Class "
       "Depreciable Assets 1 computers and data handling equipment together with peripheral "
       "devices. 2 buses and minibuses, goods vehicles; construction and earthmoving equipment, "
       "heavy general purpose or specialised trucks, trailers and trailer-mounted containers; "
       "plant and machinery used in manufacturing. 3 railroad cars, locomotives, and equipment; "
       "office furniture, fixtures, and equipment; any depreciable asset not included in another "
       "class. 4 buildings, structures and similar works of a permanent nature. 5 intangible "
       "assets, excluding goodwill.", paragraph="1"),
    _c("CHUNK-IRA-2017-SCH4-P002-3", A2017,
       "(3) The number of years applicable to a depreciable asset referred to in subparagraph (2) "
       "shall be: Class Number of Years 1 5 2 5 3 5 4 20 5 The actual useful life of the "
       "intangible asset, or where the intangible asset has an indefinite useful life, 20.",
       paragraph="2"),
    _c("CHUNK-IRA-AMEND-10-2021-S001-3", A2021,
       "(3) The provisions of sections referred to in Table ‘A’ set out in this Amendment Act "
       "shall be deemed to have come into operation on April 1, 2021.", "1", "3"),
    _c("CHUNK-IRA-AMEND-10-2021-S054-1", A2021,
       "(1) in the table in subparagraph (1) of paragraph 1 of that Schedule, by the addition, "
       "immediately after Class 5, of the following new Class:- “6 milking machines with latest "
       "technology, used to manufacture local liquid milk related products.”;", "54", "1", NOTE),
    _c("CHUNK-IRA-AMEND-10-2021-S054-2", A2021,
       "(2) in paragraph 2 of that Schedule- (a) in the table in subparagraph (3) of that "
       "paragraph, by the addition, immediately after Class 5, of the following new Class:- “6 "
       "2.”; (b) in subparagraph (4) of that paragraph- ...", "54", "2", NOTE),
    _c("CHUNK-IRA-AMEND-10-2021-S061", A2021,
       "Table ‘A’ (section 1) Column I | Column II Section number of this Act | Section number "
       "of the principal enactment which is amended 6 | 11 7 | 14 54(1) | the table in "
       "subparagraph (1) of paragraph 1 of the Fourth Schedule 54(2)(a) | the table in "
       "subparagraph (3) of paragraph 2 of the Fourth Schedule 54(3) | paragraph 4", "61"),
]  # fmt: skip


def test_classes_and_years_are_read_from_the_schedule_and_the_amending_act():
    got = [(a.cls, a.years, a.rate, a.start, a.document_id) for a in asset_classes(CHUNKS)]
    assert got == [
        ("1", 5, 20.0, None, A2017), ("2", 5, 20.0, None, A2017), ("3", 5, 20.0, None, A2017),
        ("4", 20, 5.0, None, A2017), ("5", None, None, None, A2017),
        ("6", 2, 50.0, date(2021, 4, 1), A2021),  # Table 'A': 54(2)(a) deemed from April 1, 2021
    ]  # fmt: skip
    milking = asset_classes(CHUNKS)[-1]
    assert milking.description.startswith("milking machines") and "2 years" in milking.summary


def test_without_table_a_a_new_class_starts_when_the_act_was_certified():
    chunks = [c for c in CHUNKS if c.chunk_id != "CHUNK-IRA-AMEND-10-2021-S061"]
    (milking,) = [a for a in asset_classes(chunks, {A2021: date(2021, 5, 13)}) if a.cls == "6"]
    assert milking.start == date(2021, 5, 13)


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


def test_an_asset_returns_its_class_rate(data):
    (r,) = _ask(data, "I bought a delivery van for my business. What capital allowance?").results
    assert r.rule_key == "capital_allowance_class_2" and r.rule_type == "deduction"
    assert r.values.rate_percent == 20.0 and "5 years" in r.text
    assert "road vehicle" in r.text  # only commercial vehicles qualify
    (r,) = _ask(data, "Depreciation on the shop building I bought").results
    assert r.rule_key == "capital_allowance_class_4" and r.values.rate_percent == 5.0


def test_intangible_assets_have_no_fixed_rate(data):
    (r,) = _ask(data, "Can I write off the patent I bought?").results
    assert r.rule_key == "capital_allowance_class_5" and r.values is None
    assert "useful life" in r.text


def test_a_class_added_later_is_not_in_force_before_it_was_added(data):
    early = _ask(data, "Capital allowance on a milking machine for my dairy", day="2020-06-01")
    assert early.results == [] and "NO_RULE_IN_FORCE_ON_DATE" in early.warnings
    (r,) = _ask(data, "Capital allowance on a milking machine for my dairy").results
    assert r.rule_key == "capital_allowance_class_6" and r.values.rate_percent == 50.0


def test_capital_allowance_in_general_returns_every_class_and_everyday_words_do_not(data):
    keys = {r.rule_key for r in _ask(data, "What capital allowance rates apply?").results}
    assert keys == {f"capital_allowance_class_{n}" for n in "123456"}
    assert _ask(data, "I work in a building near the beach. Is the bus free?").results == []
    by_type = _ask(data, None, rule_types=["deduction"])
    assert len(by_type.results) == 6  # one rule per class, all in force in 2025
