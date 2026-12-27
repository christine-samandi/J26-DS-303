# Component 3 — GraphRAG Knowledge Base & Regulatory Retrieval
Owner: Elvitigala C S (IT23280724)

Builds a versioned knowledge graph of Sri Lankan individual income tax rules (Inland Revenue
Act No. 24 of 2017 and its amendments) using lightweight, non-LLM extraction, and serves
evidence-traceable, confidence-scored, point-in-time retrieval to C1 and C4.

**Contract:** requests and responses follow
`contracts/schemas/retrieval_request.schema.json` and `retrieval_output.schema.json`.
See `contracts/mock_data/retrieval_output_examples/README.md` for examples and consumer rules.

**Validation (Pydantic):** the contract is defined as Pydantic models in the shared package
`contracts/j26_contracts/retrieval.py` (the JSON Schema files are generated from them). C3 uses
the same models as C1 and C4: FastAPI rejects bad requests with them (422 with the exact field
and reason) and documents every field at `/docs`. Every response is validated by the models,
then double-checked against the generated JSON Schema.

The models also enforce rules JSON Schema cannot express:
- `in_force_on_as_of_date` must match the rule's `valid_from`/`valid_to` and the queried date
- `valid_to` cannot be before `valid_from`
- results are ranked 1..n in order
- with `include_history: false`, only rules in force on the date are returned

## Status

| Part | Folder | Status |
|---|---|---|
| Contract + mock API | `retrieval_api/`, `contracts/j26_contracts/` | ✅ v1.0.0 (mock mode, Pydantic-validated) |
| Data acquisition + PDF parsing | `data_collection/` | ✅ Phase 1 (full Act series: 2017 Act + 6 amendments; parser tuned on the real PDFs: 379/379 sections, all 6 schedules) + 5 IRD notices to taxpayers (guidance, see below) |
| Ground truth | `ground_truth/` | ✅ rule versions (personal relief V1–V4, tax bands B1–B4, all verified; the six other Fifth Schedule reliefs in `relief_versions.csv`, to be verified); entity answer key (10 core chunks, 246 entities) |
| Entity extraction (spaCy + regex) | `entity_recognition/` | ✅ Phase 2: 1,324 chunks, 10 entity types; blind P 0.97 / R 1.00, adjudicated P = R = 0.996 (10 core chunks) |
| Knowledge graph + versioning (Neo4j) | `knowledge_graph/` | ✅ Phase 3: rule versions rebuilt from the Acts (35/35 exact: personal relief, tax bands, Fifth Schedule para 2(b)–(g) through the general relief engine; the PAYE/APIT credit, rent withholding and business deductions through provision rules; capital allowance rates for each asset class); graph builder |
| Vector store (ChromaDB) + hybrid retrieval | `vector_store/` | ✅ dense embeddings (`BAAI/bge-base-en-v1.5`) in ChromaDB; dense flat-RAG baseline; hybrid GraphRAG measured by ablation (dense off by default, see below) |
| Indexing cost vs LLM extraction | `evaluation/indexing_cost.py` | ✅ whole pipeline timed on all 7 Acts (~3 s, 0 tokens, deterministic); LLM baseline (Gemini) scored on the same gold chunks |
| GraphRAG retrieval | `retrieval_api/` | ✅ Phase 4: text + graph neighbourhood + date filter, contract output, confidence (`C3_MODE=graphrag`) |

## How to run standalone

Requires Python 3.11+ and Docker Desktop (for Neo4j).

```bash
cd backend/component3-graphrag
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -e ..\..\contracts        # shared contract models (macOS/Linux: ../../contracts)
pip install -e ".[dev,api,graph,ingest]"

copy .env.example .env            # macOS/Linux: cp .env.example .env  — then set NEO4J_PASSWORD

pytest                            # contract, model, API, data collection and parser tests
ruff check .                      # lint
```

**Phase 1: collect and parse the corpus**
```bash
python -m data_collection.download     # 7 official Acts -> raw_regulatory_docs/ + manifest.csv
python -m data_collection.parse        # -> data/processed/<document_id>.json (sections, schedules)
python -m data_collection.inspect_pdf raw_regulatory_docs/IRA_AMEND_02_2025_E.pdf   # layout check
```
If a site blocks the script, download the PDF in a browser and run
`python -m data_collection.download --register <DOC_ID> <path-to-pdf>`.

**Phase 2: extract tax entities (no LLM)**
```bash
pip install -e ".[nlp]"                # spaCy (no language model download needed)
python -m entity_recognition.extract   # data/processed -> data/extracted/<document_id>.json
python -m entity_recognition.extract --text "Rs. 1,800,000 from April 1, 2025"   # quick check
```

**Phase 2: measure extraction (precision / recall / F1)**
```bash
python -m entity_recognition.annotation  # -> ground_truth/entity_annotations.xlsx (30 chunks)
# annotate by hand in Excel (see the Guide sheet), type "done" on each finished chunk
python -m entity_recognition.evaluate    # scores -> data/evaluation/
```

**Start Neo4j and check the connection**
```bash
docker compose up -d
python -m knowledge_graph.connection   # → "Connected to Neo4j Kernel 5.x ..."
```
Neo4j Browser: http://localhost:7474 (user `neo4j`, password from `.env`).

**Hybrid retrieval: dense vectors next to word matching**
```bash
pip install -e ".[vector]"             # ChromaDB + sentence-transformers (downloads PyTorch, CPU)
python -m vector_store.index           # embed every chunk into .chroma/ (first run downloads the
                                       # model, ~440 MB; later runs embed only new/changed chunks)
python -m evaluation.dense_tuning      # how close each test question is to each rule ->
                                       # data/evaluation/dense_tuning.csv
python -m evaluation.hybrid_ablation   # GraphRAG with and without dense vectors, all sets ->
                                       # data/evaluation/hybrid_ablation.csv
```
GraphRAG can mix closeness in meaning into its text score (`C3_DENSE_WEIGHT`, 0..1: share of
the dense cosine next to word coverage) and can let a relief or provision rule match a question
that means it without naming it (`C3_MEANING_COSINE`: cosine of the question with the rule's own
words). Both are **off by default**, because the ablation (bge-base, 20 Dec 2026) shows they add
nothing on our question sets:

| Set (answerable + out-of-scope) | Flat RAG BM25 | Flat RAG dense | GraphRAG text only | + dense 0.25 / 0.5 | + meaning gate 0.75 / 0.80 |
|---|---|---|---|---|---|
| dev (50 + 12): correct answer / refused | 8% evidence @1 / 0% | 22% / 0% | **100% / 100%** | 98% / 100% | 100% / 100% |
| stress (12 + 4) | 8% / 0% | 25% / 0% | **100% / 100%** | 100% / 100% | 100% / 100% |
| paraphrase (18 + 8, no rule words) | 0% / 0% | 6% / 0% | **0% / 100%** | 0% / 100% | 0% / 100% |

(Paraphrase H18, "a delivery van ... write off part of its cost", was relabelled from the general
capital allowance rule to Class 2 after this run: it was written before the class rules existed.
With that label GraphRAG text only answers 1 of 18 paraphrases.)

(Flat RAG has no answer, only text: the first number is correct evidence @1.) Dense vectors beat
BM25 as a flat retriever, but neither comes near the graph. Inside GraphRAG they cost one dev
answer, and the meaning gate never fires: with bge-small and bge-base the correct rule was the
closest one for only 9 of 18 paraphrases, and any cosine low enough to let them through also
let out-of-scope questions through (`python -m evaluation.dense_tuning`). GraphRAG's weakness
is everyday wording with no rule words: it refuses rather than answers wrongly. The model is
`C3_EMBEDDING_MODEL` (default `BAAI/bge-base-en-v1.5`); without the index or the `vector`
extras everything works as before.

**IRD notices: guidance next to the law**
```bash
python -m data_collection.download     # the 5 notices are in the registry (document_type notice)
python -m data_collection.notices      # split each notice into its numbered items ->
                                       # data/processed/notices/
python -m evaluation.guidance          # link accuracy + do the notices agree with the Acts?
```
Each time an amendment Act changes individual income tax, the Inland Revenue Department
publishes a "Notice to Taxpayers" explaining it in plain words. C3 holds the five that explain
the amendments for individuals: PN/IT/2020-04 (the 2020 changes), PN/IT/2022-03 (Act No. 45 of
2022), PN/IT/2023-02 (Act No. 4 of 2023), PN/IT/2025-01 (Act No. 2 of 2025) and
SEC/PN/IT/2026/02 (Act No. 11 of 2026). Act No. 14 of 2023 (provident and pension fund rates)
has no such notice. The Acts themselves are the gazetted laws; separate Gazette issues
(regulations) and IRD circulars are not in the corpus yet.

Notices are **guidance, not law**: rule values and dates still come only from the Acts. Each
notice item that explains one of C3's rules (64 items, 21 links) becomes a `Guidance` node
linked to the rule version (`(:Guidance)-[:EXPLAINS]->(:RuleVersion)`), and C3's answers carry
it in the optional `guidance` field, e.g. personal relief V4 with "IRD notice PN/IT/2025-01 of
26.03.2025, item 1 (Personal Relief). Guidance, not law." Items about companies, TIN,
registration or courts stay unlinked. Notices live apart from the Act chunks, so retrieval
scores are unchanged.

| Check (22 Dec 2026) | Result |
|---|---|
| Links vs hand-checked `ground_truth/notice_links.csv` | 21/21 right, 21/21 found (precision = recall = 1.00) |
| Values stated in the notice agree with C3's values from the Acts | 15 of 16 (12 exactly; 3 pro rata for the split 2019/20 year, e.g. employment relief Rs. 525,000 = 700,000 × 9/12) |

The one remaining link has no value in its text (quarterly AIT statements). The linking
patterns were written while reading these five notices, so the link score shows the linker
works on them; it is not an independent test. The value agreement is independent: the values
come from the Acts, the notices are IRD's own statement of them.

**Phase 3: rule versions and the knowledge graph**
```bash
python -m knowledge_graph.versions     # rebuild rule histories from the Acts, score vs ground_truth/
pip install -e ".[graph]"
python -m knowledge_graph.build        # (re)build the whole graph in Neo4j (--dry-run: no database)
```
Try in Neo4j Browser:
```cypher
MATCH (v:RuleVersion)-[:VERSION_OF]->(:Rule {rule_key:'personal_relief'})
OPTIONAL MATCH (v)-[:DEFINED_IN]->(c:Chunk)
RETURN v, c
```

**The general relief engine** (`knowledge_graph/reliefs.py`). Every relief in Fifth Schedule
paragraph 2, not only personal relief, is rebuilt by one method: the 2017 wording is split into
its subparagraphs, every amendment is applied in order (subparagraph replaced, words
substituted, new subparagraphs added), and the value (fixed amount, cap or percentage) and
period are read from the latest wording. A new subparagraph with no date of its own starts on
its section's operation date (the Act's Table 'A'). Only names, conditions and question words
are written by hand (`RELIEFS`); values and dates come from the Acts.

| Relief | Para | Value | In force |
|---|---|---|---|
| Employment relief | 2(b) | up to Rs. 700,000 | 2018-04-01 .. 2019-12-31 (withdrawn) |
| Rent relief | 2(c) | 25% of rental income | 2018-04-01 .. now |
| Senior citizen interest relief | 2(d) | up to Rs. 1,500,000 | 2018-04-01 .. 2019-12-31 (withdrawn) |
| Foreign-currency service income | 2(e) | up to Rs. 15,000,000 | 2018-04-01 .. 2019-12-31 (withdrawn) |
| Expenditure relief (health, education, housing loan, pension, shares) | 2(f) | up to Rs. 1,200,000 | 2020-01-01 .. 2022-12-31 (withdrawn) |
| Solar panel relief | 2(g) | up to Rs. 600,000 | 2021-04-01 .. now |

**Who may deduct the reliefs (s.52).** Every paragraph 2 relief is for an individual resident
in Sri Lanka (s.52(2)). A non-resident individual who is a citizen of Sri Lanka gets the
personal relief (2(a)) only (s.52(3)); a non-resident who is not a citizen gets none. So
`personal_relief` applies to `resident_individual` and `non_resident_individual`, its text states
the citizenship condition and its evidence includes s.52(2) and s.52(3); every other relief
applies to `resident_individual` only. The contract has no citizenship field: with
`taxpayer_category: "non_resident_individual"` (or a question that says the person lives or works
abroad, e.g. "I work in Dubai") only the personal relief is returned, with the condition; a
question that says the person is not a citizen ("foreigner", "Indian national") gets no
personal relief when non-resident. A resident foreigner is a resident and gets every relief.

**Provision rules** (`knowledge_graph/provisions.py`). Rules stated by sections of the Act
rather than by the reliefs list: a credit for tax deducted at source, tax a payer must
withhold, and what a business may (or may not) deduct. Each rule names the provisions that state it, one per version; the engine collects
each provision's words in every Act (the 2017 text, the section or subsection an amending Act
inserts, and later words substituted into it), reads the period from those words ("with effect
from", "prior to"; else the date the amending Act's Table 'A' says its section came into
operation, else the date it was certified) and the rate from the First Schedule item, and builds the versions with the
same timeline code. Only names, summaries and question words are written by hand.

| Rule | Version | Provision | Value | In force |
|---|---|---|---|---|
| Credit for tax deducted from employment income | V1 PAYE | s.83(1) | credit (no fixed amount) | 2018-04-01 .. 2019-12-31 |
| | V2 APIT on consent | s.83A(1), Act No. 10 of 2021 | credit | 2020-04-01 .. 2022-12-31 |
| | V3 APIT on every employee | s.83A(1A), Act No. 45 of 2022 | credit | 2023-01-01 .. now |
| Tax deducted from rent | V1 withholding | s.84(1)(a)(i) + First Sch. para 10 | 10% | 2018-04-01 .. 2019-12-31 |
| | V2 AIT on request | s.84A(1), Act No. 10 of 2021 | rate set by the CGIR | 2020-04-01 .. 2022-12-31 |
| | V3 AIT | s.84A(1A) + para 10(1)(d), Acts No. 45 of 2022 / 4 of 2023 | 0% up to Rs. 100,000 a month, 10% of the full rent above | 2023-01-01 .. now |

The tax deducted is a credit under s.89(2) in every version (employment income and rent are
not final withholding payments, s.88(1A)). Between 1 January and 31 March 2020 neither rule
was in force, so the API answers `NO_RULE_IN_FORCE_ON_DATE`. In the contract a credit has
`rule_type: "other"` and no `values` (the amount is what was deducted, on the user's
document); rent withholding has `rule_type: "tax_rate"`, `values.rate_percent` and, from 2023,
the threshold in `values.amount` with `period: "month"`. Like reliefs, these rules are returned
for a text question only when it asks about them; C1's `relief`/`tax_slab` request is
unchanged.

Business and self-employment deductions (`rule_type: "deduction"`, for `business` income, and
`investment` where the section covers it):

| Rule | Version | Provision | What the Act says | In force |
|---|---|---|---|---|
| Main deduction | V1 | s.11(1), with s.10 | expenses incurred in producing the income; not capital, nothing listed in s.10 | 2018-04-01 .. now |
| Large cash payments | V1 | s.10(2A), Act No. 4 of 2023 (amended by Act No. 11 of 2026) | Rs. 500,000 or more paid in cash in a day / one transaction is not deductible | 2023-05-08 .. now |
| Repairs and improvements | V1 | s.14(2) | repair or improvement up to 5% (Class 4) / 20% (other) of written down value | 2018-04-01 .. 2021-03-31 |
| | V2 | s.14(2), Act No. 10 of 2021 | the limit applies to improvements only | 2021-04-01 .. 2022-03-31 |
| | V3 | s.14(4), Act No. 45 of 2022 | written down value zero: spread over 12 / 3 years | 2022-04-01 .. now |
| Marketing and communication | V1 | s.15A, Act No. 10 of 2021 | deductible even if capital | 2021-04-01 .. now |
| Losses carried forward | V1 | s.19(1) | unrelieved losses of the previous 6 years | 2018-04-01 .. now |
| Capital allowances | V1 | s.16(1), Fourth Schedule | allowances for depreciable assets | 2018-04-01 .. 2022-03-31 |
| | V2 | s.16(3A), Act No. 45 of 2022 | total allowances can never exceed cost | 2022-04-01 .. now |

These are conditions, not amounts: `values` is empty except for the cash rule, whose limit is
in `values.amount` with `period: "one_off"`.

Capital allowance rates (`knowledge_graph/capital_allowances.py`), one rule per asset class,
`rule_type: "deduction"` with the yearly rate in `values.rate_percent` (straight-line: 100 /
years). The classes and years are read from the Fourth Schedule (paragraphs 1(1) and 2(3)); a
class added by a later Act starts on the date its Table 'A' gives.

| Rule key | Assets | Years | Rate a year | In force |
|---|---|---|---|---|
| `capital_allowance_class_1` | computers and data handling equipment | 5 | 20% | 2018-04-01 .. now |
| `capital_allowance_class_2` | buses, goods vehicles, construction equipment, trucks, trailers, plant and machinery used in manufacturing | 5 | 20% | 2018-04-01 .. now |
| `capital_allowance_class_3` | any other depreciable asset (furniture, office equipment, vessels, aircraft, ...) | 5 | 20% | 2018-04-01 .. now |
| `capital_allowance_class_4` | buildings and structures | 20 | 5% | 2018-04-01 .. now |
| `capital_allowance_class_5` | intangible assets (not goodwill) | useful life, or 20 if indefinite | none (`values` empty) | 2018-04-01 .. now |
| `capital_allowance_class_6` | milking machines for local liquid milk products (Act No. 10 of 2021) | 2 | 50% | 2021-04-01 .. now |

A class is returned for a text question when the question names its asset ("van", "laptop",
"building") together with its cost ("bought", "claim", "depreciation"); "capital allowance"
alone returns every class. Ask with `rule_types=["deduction"]` and `top_k` up to 20 to get every
deduction.

A withdrawn relief has status `outdated`; asked about on a date it is not in force, the API
returns no result and the warning `NO_RULE_IN_FORCE_ON_DATE` (with `include_history`, the
version and its dates). Not yet covered: exemptions (Third Schedule).

Qualifying payments (`knowledge_graph/qualifying_payments.py`): what an individual gives that
s.52(1) deducts in arriving at taxable income (Fifth Schedule, paragraph 1), `rule_type:
"deduction"`. Each version's start date ("with effect from April 1, 2021", "on or after April 1,
2025") and the charity limit ("Rupees seventy five thousand") are read from the Acts; a version
ends the day before the next starts.

| Rule key | Version | Provision | What | In force |
|---|---|---|---|---|
| `charity_donation` | V1 | Fifth Schedule para 1(a) | donation to an approved charity, up to one-third of taxable income or Rs. 75,000 (`values.cap`) | 2018-04-01 .. 2025-03-31 |
| | V2 | para 1(a)(i), Act No. 11 of 2026 s.40 | also registered social service organisations providing health care; same limit | 2025-04-01 .. now |
| `government_donation` | V1 | para 1(b) | donation to the Government, a local authority, a university, a Government fund...: in full | 2018-04-01 .. 2025-03-31 |
| | V2 | s.52(4), Act No. 11 of 2026 s.5 | what the year's income cannot absorb (Government, Government funds) is carried forward | 2025-04-01 .. now |
| `samurdhi_shop_contribution` | V1 | para 1(d), Act No. 10 of 2021 | contribution to set up a shop for a woman from a Samurdhi family | 2021-04-01 .. now |
| `film_cinema_expenditure` | V1 | para 1(f), Act No. 10 of 2021 | film production, new or upgraded cinema, up to one-third of taxable income, carried forward | 2021-04-01 .. now |

Paragraphs 1(c) and 1(e) are for public corporations and banks, so they are not modelled. A
question names a payment by its words ("charity", "Government fund", "Samurdhi", "film"); a
bare "donation" or "qualifying payment" returns each kind. Giving to a charity is not a question
about a charity's tax: "I donated to a charitable institution" is answered for the donor.
IRD notices PN/IT/2020-04 (item 3) and SEC/PN/IT/2026/02 (item 4) are attached as guidance.

**Adding a newly published Act** (no full rebuild; see `DEMO.md`)
```bash
python -m knowledge_graph.build --until 2025-01-01      # the graph as it was known before 2025
python -m knowledge_graph.update DOC-IRA-AMEND-02-2025  # new Act -> new versions + change report
```

**Law monitor, automatic updates and notifications** (keeping the knowledge base current)
```bash
python -m data_collection.monitor              # check the IRD Acts page now; add what is safe
python -m data_collection.monitor --every      # keep checking, once a month
python -m data_collection.monitor --list       # what was found: added / held (with reason)
python -m data_collection.monitor --retry URL  # run the checks again on a held document
```
1. The monitor finds an income tax PDF that is not in the corpus.
2. `knowledge_graph.auto_update` adds it **by itself if all seven safety checks pass**: it is a
   PDF; its cover page says "Inland Revenue (Amendment) Act, No. N of YYYY" (it is registered
   from that); it is not already in the corpus; it parses without warnings; no rule version
   disappears; every hand-verified version is still rebuilt exactly (only an open-ended version
   may get an end date); all values are possible (amounts > 0, rates 0-100%, bands in order).
   If any check fails, nothing changes (registry, files and graph are put back) and the
   document is HELD with the reason in a maintainer notification.
3. Added: the graph is updated, the API reloaded, and the change is recorded as a
   `law_change` notification (GET /notifications) in plain words with the Act's sentence.

Future improvement: deliver each change to the in-app inbox of the users whose saved
calculations it affects, once the app has user accounts.

**Phase 4: ask the graph (Neo4j running, graph built)**
```bash
python -m retrieval_api.graph_backend "What personal relief can I claim?" --date 2024-06-01
python -m retrieval_api.graph_backend "tax slabs" --date 2021-06-01 --history
python -m retrieval_api.graph_backend "Can I claim relief for solar panels?" --date 2025-06-01
python -m retrieval_api.graph_backend "What reliefs can I claim?" --date 2021-06-01
```
Set `C3_MODE=graphrag` in `.env` to make the API below answer from the graph instead of the
mock examples (restart the API after rebuilding the graph).

**Phase 5: evaluate retrieval (GraphRAG vs flat RAG)**
```bash
python -m evaluation.retrieval                  # questions in ground_truth/retrieval_questions.csv
python -m evaluation.retrieval --questions ground_truth/stress_questions.csv   # everyday wording
python -m evaluation.retrieval --questions ground_truth/retrieval_questions_heldout.csv
```
Scores -> `data/evaluation/retrieval_scores.json` and `retrieval_per_question.csv`.

**Indexing cost: this pipeline vs LLM extraction (proposal 3.4)**
```bash
python -m evaluation.indexing_cost                     # Part A: time every indexing stage
pip install -e ".[llm]"                                # once, for Part B
python -m evaluation.indexing_cost --llm gemini        # + Part B (GEMINI_API_KEY in .env)
python -m evaluation.indexing_cost --llm gemini --price-in 0.30 --price-out 2.50
```
Part A times parse -> chunk -> extract -> versions -> graph rows on the whole corpus and checks
that extraction gives the same output twice. Part B sends each gold chunk (the same 10 chunks,
246 entities) to the LLM with the annotation guide, scores it with the same scorer
(`entity_recognition.evaluate`), runs it twice for consistency, and projects tokens, time and
cost to the whole corpus. Prices are not built in: take them from the provider's price page.
Limits: the LLM is measured on the gold chunks and scaled up; results depend on the model and
prompt (both recorded in `data/evaluation/indexing_cost.json`).

**Run the retrieval API**
```bash
uvicorn retrieval_api.app:app --reload --port 8003
```
Interactive docs: http://localhost:8003/docs

```bash
curl -X POST http://localhost:8003/retrieve -H "Content-Type: application/json" ^
  -d "{\"schema_version\":\"1.0.0\",\"request_id\":\"demo-1\",\"query_text\":\"personal relief\",\"as_of_date\":\"2021-06-01\",\"include_history\":true}"
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness + current mode |
| POST | `/retrieve` | Retrieval (body = `RetrievalRequest`, response = `RetrievalOutput`) |
| POST | `/reload` | Re-read the graph after `knowledge_graph.update` |
| GET | `/notifications` | Law-change notifications, newest first (`?audience=users\|admin&since=...`) |

Invalid requests get `422` with the list of contract errors. Every response is validated
against the output schema before it is sent.

## Confidence levels and calibration

| Level | Score | Suggested decision downstream |
|---|---|---|
| high | ≥ 0.80 | Pass |
| medium | 0.50 – 0.79 | Regenerate / check |
| low | < 0.50 | Human review |

**Calibration** (proposal 3.4: "calibration curve against ground-truth correctness"):
```bash
pip install -e ".[plots]"
python -m evaluation.calibration     # -> data/evaluation/calibration.json, calibration.png,
                                     #    calibration_results.csv (every result, labelled)
```
Every result GraphRAG returns for the dev, stress and paraphrase questions (104 questions, up
to 5 results each) is labelled correct when it is the expected rule and version in force on the
question's date; any result for an out-of-scope question is wrong. Result (20 Dec 2026):

| Confidence | Results | Mean confidence | Correct |
|---|---|---|---|
| 0.6 – 0.7 | 14 | 0.675 | 64% |
| 0.7 – 0.8 | 30 | 0.746 | 70% |
| 0.8 – 0.9 | 22 | 0.866 | 100% |
| 0.9 – 1.0 | 11 | 0.981 | 100% |

ECE (expected calibration error) **0.065**, Brier score 0.128. **High** confidence was right 33
of 33 times; **medium** 30 of 44: the first result 30 of 31 times, while the 13 wrong ones are
results ranked second or lower, mostly a related rule shown next to the one asked (rent relief
next to tax deducted from rent; the general capital allowance rule next to an asset class). No
result scored low: a question C3 cannot answer gets no result at all (refused), which is the
signal for human review. The scores are slightly under-confident at the top and over-confident
in the middle; the weights stay as they are (fitting them on these same questions would only
measure the fit), and the held-out set will check them.

## Dependency groups

Install only what you need: `ingest` (scraping/PDF), `nlp` (spaCy), `graph` (Neo4j),
`vector` (ChromaDB + sentence-transformers), `llm` (Gemini, cost baseline only), `api` (FastAPI), `dev` (tests/lint), or `all`.
