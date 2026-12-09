"""Pure-logic tests: no database, no models."""

import re

import pytest

from ragevals import golden, harness, metrics
from ragevals.answer import answer, check_citations
from ragevals.chunking import chunk_labels, split_words
from ragevals.retrieve import Hit, RerankRetriever, rrf_fuse
from tests.fakes import MINI_CORPUS, OverlapReranker


def hit(id_: str, source: str = "x", rank: int = 1) -> Hit:
    slug, section, _ = id_.split(":")
    return Hit(id_, slug, section, f"{slug} header", f"body of {id_}", 0.0, {source: rank})


# --- chunking ---


def test_split_words_overlaps_and_covers_everything():
    words = [f"w{i}" for i in range(25)]
    parts = split_words(" ".join(words), size=10, overlap=3)
    assert parts[0].split() == words[:10]
    assert parts[1].split()[:3] == words[7:10]  # overlap
    assert parts[-1].split()[-1] == "w24"  # nothing dropped


def test_split_words_short_text_is_one_chunk():
    assert split_words("a b c", 10, 3) == ["a b c"]
    assert split_words("", 10, 3) == []


def test_split_words_rejects_bad_params():
    with pytest.raises(ValueError):
        split_words("a b", 5, 5)


def test_chunks_stay_inside_sections_and_carry_headers():
    chunks = chunk_labels(MINI_CORPUS, size=8, overlap=2)
    assert {c.section for c in chunks if c.slug == "metformin"} == {"boxed_warning", "contraindications"}
    c = next(c for c in chunks if c.id == "metformin:boxed_warning:0")
    assert c.header == "Glucophage (metformin hydrochloride). Boxed warning."
    assert c.text().startswith(c.header) and not c.text(with_header=False).startswith("Glucophage")


# --- metrics ---


def test_metrics_basic():
    rel = [False, True, False, True]
    assert metrics.hit_at_k(rel, 1) == 0.0
    assert metrics.hit_at_k(rel, 2) == 1.0
    assert metrics.reciprocal_rank(rel) == 0.5
    assert metrics.reciprocal_rank([False] * 10) == 0.0


def test_ndcg_perfect_and_partial():
    assert metrics.ndcg_at_k([True, True, False], total_relevant=2) == pytest.approx(1.0)
    assert 0 < metrics.ndcg_at_k([False, True], total_relevant=1) < 1
    assert metrics.ndcg_at_k([False, False], total_relevant=0) == 0.0


def test_entity_recall_counts_distinct_targets():
    found = [{"a"}, set(), {"a"}, {"b"}]
    assert metrics.entity_recall(found, ["a", "b"], k=3) == 0.5
    assert metrics.entity_recall(found, ["a", "b"], k=4) == 1.0


# --- fusion and rerank ---


def test_rrf_rewards_agreement_between_retrievers():
    vec = [hit("a:s:0", "vector", 1), hit("b:s:0", "vector", 2), hit("c:s:0", "vector", 3)]
    lex = [hit("c:s:0", "lexical", 1), hit("b:s:0", "lexical", 2)]
    fused = rrf_fuse([vec, lex], k=3)
    # c: 1/63 + 1/61 = 0.03227 edges out b: 1/62 + 1/62 = 0.03226; a (one list only) is last
    assert [h.id for h in fused] == ["c:s:0", "b:s:0", "a:s:0"]
    assert fused[0].sources == {"vector": 3, "lexical": 1}


def test_rerank_reorders_by_reranker_score():
    class Base:
        name = "base"

        def search(self, query, k=10):
            return [hit("warfarin:x:0"), hit("metformin:x:0")]

    out = RerankRetriever(Base(), OverlapReranker()).search("metformin body", 2)
    assert out[0].id == "metformin:x:0"
    assert out[0].sources["rerank"] == 1


# --- golden set ---


def test_golden_relevance_rules():
    item = golden.Item("t", "lookup", "q", ("warfarin",), ("boxed_warning",), re.compile("bleed", re.I))
    assert item.is_relevant("warfarin", "boxed_warning", "major BLEEDING")
    assert not item.is_relevant("warfarin", "drug_interactions", "bleeding")
    assert not item.is_relevant("warfarin", "boxed_warning", "no match")
    assert not item.is_relevant("metformin", "boxed_warning", "bleeding")


def test_golden_validate_flags_unanswerable_items():
    good = golden.Item("ok", "keyword", "q", ("warfarin",), (), re.compile("INR"))
    bad = golden.Item("bad", "keyword", "q", ("warfarin",), (), re.compile("grapefruit"))
    chunks = [(c.slug, c.section, c.body) for c in chunk_labels(MINI_CORPUS, 50, 10)]
    assert golden.validate([good, bad], chunks) == ["bad: no relevant chunk for warfarin"]


def test_committed_golden_set_loads():
    from ragevals.config import settings

    items = golden.load(settings().golden_path)
    assert len(items) >= 50
    assert {i.cls for i in items} == set(golden.CLASSES)


# --- harness and gate ---


def run_with(scores_by_class: dict[str, float]) -> dict:
    return {"summary": {"classes": {c: {"mrr@10": v, "hit@5": v} for c, v in scores_by_class.items()}}}


def test_gate_passes_within_tolerance_and_fails_per_class():
    base = run_with({"lookup": 0.9, "keyword": 0.9})
    assert harness.gate(run_with({"lookup": 0.89, "keyword": 0.95}), base) == []
    failures = harness.gate(run_with({"lookup": 0.99, "keyword": 0.80}), base)
    assert failures and all(f.startswith("keyword") for f in failures)  # average rose, one class dropped


def test_gate_fails_when_a_class_disappears():
    assert harness.gate(run_with({"lookup": 0.9}), run_with({"lookup": 0.9, "reverse": 0.5})) == [
        "reverse: missing from current run"
    ]


def test_harness_scores_a_fake_retriever():
    class Fixed:
        name = "fixed"

        def search(self, query, k=10):
            return [hit("metformin:boxed_warning:0"), hit("warfarin:boxed_warning:0")]

    item = golden.Item("w", "reverse", "which drug bleeds?", ("warfarin",), ("boxed_warning",))
    r = harness.evaluate_item(item, Fixed(), n_relevant=1)
    assert r.first_relevant_rank == 2
    assert r.scores["mrr@10"] == 0.5 and r.scores["hit@1"] == 0.0 and r.scores["recall@10"] == 1.0


# --- answers ---


def test_citations_are_checked_and_mapped_by_code():
    hits = [hit("metformin:boxed_warning:0"), hit("warfarin:boxed_warning:0")]
    a = check_citations("Lactic acidosis [1]. Bleeding [2]. Made up [7].", hits, {"metformin": "u1"})
    assert [c["n"] for c in a.citations] == [1, 2]
    assert a.citations[0]["url"] == "u1"
    assert a.invalid_citations == [7]


def test_grouped_citations_count_each_number():
    hits = [hit("metformin:a:0"), hit("warfarin:a:0"), hit("carbamazepine:a:0")]
    a = check_citations("Both bleed [1, 3]. Also [2][3].", hits, {})
    assert [c["n"] for c in a.citations] == [1, 2, 3]


def test_answer_without_context_does_not_call_the_llm():
    class Boom:
        def complete(self, system, prompt):
            raise AssertionError("LLM must not be called")

    assert "do not cover" in answer("q", [], Boom(), {}).text


# --- audit round 1 ---


def test_bootstrap_intervals_cover_the_mean_and_detect_real_gaps():
    vals = [1.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.5, 1.0]
    lo, hi = metrics.bootstrap_ci(vals)
    assert lo <= sum(vals) / len(vals) <= hi
    d, lo, hi = metrics.paired_bootstrap([1.0] * 20, [0.0] * 20)
    assert d == 1.0 and lo > 0
    d, lo, hi = metrics.paired_bootstrap([1, 0] * 10, [0, 1] * 10)
    assert lo < 0 < hi  # a coin flip is not a real difference


def test_rate_limit_cost_counts_heavy_requests_more():
    from ragevals.ratelimit import Limit, RateLimiter

    rl = RateLimiter(Limit(per_ip=5, window_s=60, daily_cap=100), now=lambda: 1000.0)
    assert rl.check("a", cost=5).ok
    assert not rl.check("a").ok


def test_client_ip_prefers_proxy_headers_over_spoofable_cf_header():
    from ragevals.ratelimit import client_ip

    headers = {"x-real-ip": "5.5.5.5", "cf-connecting-ip": "1.1.1.1"}
    assert client_ip(headers, "10.0.0.1", trust_proxy=True) == "5.5.5.5"
    assert client_ip(headers, "10.0.0.1", trust_proxy=False) == "10.0.0.1"


def test_answers_without_citations_are_flagged_unless_abstaining():
    hits = [hit("metformin:a:0")]
    assert check_citations("Metformin is fine.", hits, {}).uncited
    assert not check_citations("The provided labels do not cover this.", hits, {}).uncited
    assert not check_citations("Lactic acidosis [1].", hits, {}).uncited


# --- usage events ---


def test_event_log_is_a_noop_without_a_url_and_reads_proxy_headers():
    from ragevals.events import EventLog, request_meta

    log = EventLog(None, "rag")
    log.record("page", ip="1.2.3.4")  # must not raise or start a thread
    assert log._thread is None
    meta = request_meta(
        {"x-real-ip": "203.0.113.7", "cf-ipcountry": "GB", "referer": "https://linkedin.com/"}
    )
    assert meta == {
        "ip": "203.0.113.7",
        "country": "GB",
        "referrer": "https://linkedin.com/",
        "user_agent": None,
    }


def test_event_log_rejects_junk_headers_and_bounds_volume():
    from ragevals.events import EventLog, bound_detail, request_meta

    meta = request_meta({"x-real-ip": "1.2.3.4; whois", "cf-ipcountry": "<b>"})
    assert meta["ip"] is None and meta["country"] is None
    assert request_meta({"cf-ipcountry": "gb"}, "2001:db8::1")["ip"] == "2001:db8::1"
    assert len(bound_detail({"args": "a" * 900_000}) or "") < 2100

    t = [100.0]
    log = EventLog("postgresql://unused", "rag", clock=lambda: t[0])
    log._thread = type("Alive", (), {"is_alive": lambda self: True})()  # type: ignore[assignment]
    for _ in range(5):
        log.record("page", ip="203.0.113.7")
    assert log._q.qsize() == 1
    t[0] += 1
    for i in range(50):
        log.record("search", question=f"q{i}")
    assert log._q.qsize() == 1 + 20


def test_turnstile_verify_fails_closed():
    import httpx

    from ragevals import turnstile

    def client(payload=None, boom=False):
        def handler(request):
            if boom:
                raise httpx.ConnectError("down")
            return httpx.Response(200, json=payload)

        return httpx.Client(transport=httpx.MockTransport(handler))

    assert turnstile.verify("s", "tok", "1.2.3.4", client({"success": True})) is True
    assert turnstile.verify("s", "tok", "1.2.3.4", client({"success": False})) is False
    assert turnstile.verify("s", "", None, client({"success": True})) is False
    assert turnstile.verify("s", "tok", None, client(boom=True)) is False
