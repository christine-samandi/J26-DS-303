"""Hybrid retrieval: dense embeddings next to word coverage, the graph and the date filter.

The real model is not loaded here: a stub index gives chosen cosine similarities, and a word-hash
encoder stands in for sentence-transformers when testing the ChromaDB store.
"""

from dataclasses import asdict
from datetime import date

import pytest

pytest.importorskip("spacy")

from graph_fixtures import OTHER_CHUNKS, RELIEF_CHUNKS, SLAB_CHUNKS  # noqa: E402

from data_collection.sources import load_registry  # noqa: E402
from entity_recognition.extract import extract_entities  # noqa: E402
from j26_contracts.retrieval import RetrievalRequest  # noqa: E402
from knowledge_graph.build import graph_rows  # noqa: E402
from knowledge_graph.versions import build_versions  # noqa: E402
from retrieval_api import graph_backend  # noqa: E402
from retrieval_api.graph_backend import (  # noqa: E402
    COSINE_CEILING,
    COSINE_FLOOR,
    DENSE_WEIGHT,
    similarity,
)

PARAPHRASE = "How much can I earn in a year before I owe anything to the taxman?"
UNRELATED = "When is the deadline to renew a driving licence?"
PERSONAL = "CHUNK-IRA-2017-SCH5-P002"


class StubVectors:
    """The paraphrase means "personal relief": cosine 0.9 with the personal relief wording and
    with the Fifth Schedule chunk (which lists every relief), 0.3 with anything else."""

    model = "stub-model"

    def __init__(self, chunk_ids):
        self.ids = list(chunk_ids)

    def similarity(self, query):
        close = {PERSONAL} if query == PARAPHRASE else set()
        return {cid: 0.9 if cid in close else 0.3 for cid in self.ids}

    def text_similarity(self, query, texts):
        means = query == PARAPHRASE
        return [0.9 if means and "personal relief" in t.lower() else 0.3 for t in texts]

    def search(self, query, k=5):
        return sorted(self.similarity(query).items(), key=lambda x: -x[1])[:k]


@pytest.fixture(scope="module")
def data():
    chunks = RELIEF_CHUNKS + SLAB_CHUNKS + OTHER_CHUNKS
    extracted = [
        c.to_dict() | {"entities": [asdict(e) for e in extract_entities(c.text)]} for c in chunks
    ]
    rows = graph_rows(extracted, build_versions(chunks), load_registry().documents)
    return graph_backend.from_rows(rows)


def _ask(data, text, vectors=None):
    data.vectors = vectors
    try:
        req = RetrievalRequest(schema_version="1.0.0", request_id="t", query_text=text,
                               as_of_date=date(2025, 6, 1))  # fmt: skip
        return graph_backend.retrieve(req, data)
    finally:
        data.vectors = None


def test_similarity_mixes_word_coverage_and_meaning():
    assert similarity(0.4, None) == 0.4  # no vector index: word coverage alone
    assert similarity(0.4, COSINE_FLOOR - 0.1) == pytest.approx((1 - DENSE_WEIGHT) * 0.4)
    assert similarity(0.4, COSINE_CEILING + 0.1) == pytest.approx(
        (1 - DENSE_WEIGHT) * 0.4 + DENSE_WEIGHT)  # fmt: skip
    assert similarity(1.0, 1.0) == 1.0


@pytest.fixture
def gate(monkeypatch):
    """The meaning gate is off by default; these tests switch it on at cosine 0.8."""
    monkeypatch.setattr(graph_backend, "MEANING_COSINE", 0.8)


def test_meaning_gate_is_off_by_default(data):
    assert graph_backend.MEANING_COSINE is None  # unless C3_MEANING_COSINE is set
    assert _ask(data, PARAPHRASE, StubVectors(data.chunks)).results == []


def test_a_paraphrase_is_found_through_its_meaning(data, gate):
    assert _ask(data, PARAPHRASE).results == []  # no shared words, no keyword
    out = _ask(data, PARAPHRASE, StubVectors(data.chunks))
    top = out.results[0]
    assert top.rule_key == "personal_relief" and top.validity.in_force_on_as_of_date
    assert top.confidence.components.semantic_similarity > 0.5
    assert out.metadata.embedding_model.startswith("stub-model (hybrid")
    # the shared Schedule chunk is close too, but the other reliefs' own words are not
    assert {r.rule_key for r in out.results} == {"personal_relief"}


def test_meaning_alone_does_not_answer_an_unrelated_question(data, gate):
    out = _ask(data, UNRELATED, StubVectors(data.chunks))
    assert out.results == [] and "NO_MATCH" in out.warnings


def test_dates_still_decide_the_version(data, gate):
    data.vectors = StubVectors(data.chunks)
    try:
        req = RetrievalRequest(schema_version="1.0.0", request_id="t", query_text=PARAPHRASE,
                               as_of_date=date(2021, 6, 1))  # fmt: skip
        top = graph_backend.retrieve(req, data).results[0]
    finally:
        data.vectors = None
    assert top.rule_key == "personal_relief" and top.validity.valid_from == date(2020, 1, 1)


class WordHashEncoder:
    """Stands in for a sentence-transformers model: a normalised bag of hashed words."""

    def encode(self, texts, normalize_embeddings=True):
        import numpy as np

        out = np.zeros((len(texts), 64), dtype="float32")
        for i, text in enumerate(texts):
            for word in text.lower().split():
                out[i, sum(map(ord, word)) % 64] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def test_vector_store_embeds_only_new_or_changed_chunks(tmp_path, monkeypatch):
    pytest.importorskip("chromadb")
    from vector_store import index

    monkeypatch.setattr(index, "_encoder", lambda model: WordHashEncoder())
    chunks = [c.to_dict() for c in RELIEF_CHUNKS]
    first = index.build(chunks, tmp_path, model="stub/model")
    assert first["embedded"] == first["total"] == len(chunks)
    again = index.build(chunks, tmp_path, model="stub/model")
    assert again["embedded"] == 0 and again["deleted"] == 0
    changed = [chunks[0] | {"text": chunks[0]["text"] + " amended"}] + chunks[1:-1]
    third = index.build(changed, tmp_path, model="stub/model")
    assert (third["embedded"], third["deleted"], third["total"]) == (1, 1, len(chunks) - 1)

    vectors = index.VectorIndex.load(tmp_path, "stub/model")
    assert sorted(vectors.ids) == sorted(c["chunk_id"] for c in changed)
    best, score = vectors.search(chunks[1]["text"], 1)[0]
    assert best == chunks[1]["chunk_id"] and score == pytest.approx(1.0, abs=1e-5)
    assert index.VectorIndex.load(tmp_path, "another/model") is None  # built per model
