"""Integration tests against a real Postgres + pgvector (TEST_DATABASE_URL).
Models are replaced by deterministic fakes, so these run in seconds."""

import os

import pytest
from fastapi.testclient import TestClient

from ragevals import db
from ragevals.config import Settings
from ragevals.pipeline import Stack, ingest
from tests.fakes import MINI_CORPUS, HashEmbedder, OverlapReranker

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = [pytest.mark.db, pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")]


@pytest.fixture(scope="module")
def stack():
    s = Settings(database_url=URL, chunk_words=12, chunk_overlap=3)
    info = ingest(s, HashEmbedder(), labels=MINI_CORPUS, use_cache=False)
    assert info["labels"] == 3 and info["chunks"] > 6
    conn = db.connect(URL)
    yield Stack(conn, HashEmbedder(), OverlapReranker())
    conn.close()


def test_lexical_finds_exact_rare_tokens(stack):
    hits = stack.build("lexical").search("HLA-B*1502 allele", 3)
    assert hits[0].slug == "carbamazepine"


def test_lexical_ors_terms_so_questions_still_match(stack):
    # not every word of a natural question appears in one chunk
    hits = stack.build("lexical").search("what does the INR monitoring involve for someone", 3)
    assert hits and hits[0].slug == "warfarin"


def test_lexical_returns_nothing_for_stopwords_only(stack):
    assert stack.build("lexical").search("the and of", 3) == []


@pytest.mark.parametrize("name", ["vector", "vector-no-header", "hybrid", "hybrid+rerank"])
def test_every_configuration_ranks_the_obvious_answer_first(stack, name):
    hits = stack.build(name).search("metformin lactic acidosis death", 3)
    assert hits[0].slug == "metformin"


def test_hybrid_records_which_retrievers_found_each_hit(stack):
    top = stack.build("hybrid").search("warfarin bleeding INR", 3)[0]
    assert set(top.sources) == {"vector", "lexical"}


def test_api_search(stack):
    from ragevals import api

    api.app.dependency_overrides[api.get_stack] = lambda: stack
    api.app.dependency_overrides[api.get_urls] = lambda: {"warfarin": "https://example/warfarin"}
    api.app.dependency_overrides[api.get_llm] = lambda: None
    try:
        client = TestClient(api.app)
        r = client.get("/search", params={"q": "warfarin bleeding", "retriever": "hybrid", "k": 2})
        assert r.status_code == 200
        body = r.json()
        assert body["hits"][0]["drug"] == "warfarin"
        assert body["hits"][0]["url"] == "https://example/warfarin"
        assert client.get("/search", params={"q": "x", "retriever": "nope"}).status_code == 422
        assert client.post("/ask", json={"question": "warfarin bleeding?"}).status_code == 503
        page = client.get("/")
        assert "default-src 'self'" in page.headers["content-security-policy"]
        assert page.headers["x-content-type-options"] == "nosniff"
    finally:
        api.app.dependency_overrides.clear()


def test_api_ask_with_fake_llm(stack):
    from ragevals import api

    class EchoLLM:
        def complete(self, system, prompt):
            assert "Use ONLY" in system and "[1]" in prompt
            return "Warfarin can cause major bleeding [1]. Also [9]."

    api.app.dependency_overrides[api.get_stack] = lambda: stack
    api.app.dependency_overrides[api.get_urls] = lambda: {}
    api.app.dependency_overrides[api.get_llm] = lambda: EchoLLM()
    try:
        r = TestClient(api.app).post(
            "/ask", json={"question": "warfarin bleeding risk", "retriever": "hybrid"}
        )
        assert r.status_code == 200
        body = r.json()
        assert body["citations"][0]["drug"] == "warfarin"
        assert body["invalid_citations"] == [9]
    finally:
        api.app.dependency_overrides.clear()


def test_event_log_writes_rows_in_the_background():
    import psycopg

    from ragevals.events import EventLog

    log = EventLog(URL, "rag-test")
    log.record("ask", question="tendon rupture?", detail={"citations": 4}, ms=1200, ok=True, ip="203.0.113.7")
    log.flush()
    with psycopg.connect(URL) as conn:
        row = conn.execute(
            "SELECT action, question, detail, ip FROM events WHERE app = 'rag-test'"
        ).fetchone()
        conn.execute("DROP TABLE events")
    assert row == ("ask", "tendon rupture?", {"citations": 4}, "203.0.113.7")
