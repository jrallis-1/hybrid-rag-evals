# hybrid-rag-evals

[![CI](https://github.com/jrallis-1/hybrid-rag-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/jrallis-1/hybrid-rag-evals/actions/workflows/ci.yml)

Retrieval over FDA prescribing information (44 drug labels, 1,694 chunks) in Postgres, comparing five retriever configurations: lexical, vector, vector without contextual headers, hybrid (RRF), and hybrid + cross-encoder rerank. **The point of the repo is the eval harness**: a golden set with machine-checked relevance, metrics per question class, and a CI gate that fails the build when any class regresses.

Everything runs locally with no API keys: ONNX embeddings and reranker via [fastembed](https://github.com/qdrant/fastembed), Postgres 16/17 + [pgvector](https://github.com/pgvector/pgvector). An LLM is optional and only used by `POST /ask`.

**Live demo: https://rag.pandorapc.gr**

- **Compare retrievers:** one query, all five configurations side by side. Hover a result to see where the same chunk ranks in the others, with each stage's rank (vector / lexical / rerank).
- **Evals:** the benchmark per class and metric, latency, and every question's first-relevant rank in every configuration.
- **Ask:** Gemini answers from the top 6 excerpts. Code checks that each [n] points at a retrieved excerpt, flags an answer that cites nothing, and attaches the DailyMed links.

> Research information from drug labels, not medical advice.

## Results

60 questions, 5 classes, top-10 retrieval. Latency was measured at eval time on a laptop CPU with no GPU; the live demo shows its own latency per query. Reproduce with `ragevals eval`.

**MRR@10 by question class**

| retriever | lookup | paraphrase | keyword | reverse | comparison | overall | hit@5 | p50 latency |
|---|---|---|---|---|---|---|---|---|
| `lexical` (Postgres FTS) | 0.804 | 0.544 | 0.875 | 0.395 | 0.750 | **0.674** | 0.867 | 12 ms |
| `vector` (bge-small, HNSW) | 0.917 | 0.854 | 0.861 | 0.778 | 0.958 | **0.874** | 0.967 | 15 ms |
| `vector`, no chunk headers | 0.799 | 0.854 | 0.850 | 0.722 | 0.896 | **0.824** | 0.967 | 16 ms |
| `hybrid` (RRF, k=60) | 0.875 | 0.819 | 0.861 | 0.769 | 0.938 | **0.852** | 0.967 | 27 ms |
| `hybrid+rerank` (MiniLM cross-encoder) | **1.000** | **0.917** | **1.000** | 0.792 | 0.958 | **0.933** | **0.983** | 1,844 ms |

What the numbers say:

**How sure are these numbers?** 60 questions is small. The 95% bootstrap interval for overall MRR@10 is roughly ±0.06 (`hybrid+rerank` 0.933 [0.883, 0.975], `vector` 0.874 [0.800, 0.936]). A paired bootstrap against `vector`, over the same questions, says which gaps are distinguishable from noise (95%, not corrected for the four comparisons):

| vs `vector` | Δ MRR@10 | 95% paired interval | |
|---|---|---|---|
| `hybrid+rerank` | +0.060 | [+0.004, +0.121] | distinguishable, borderline |
| `vector-no-header` | −0.049 | [−0.101, −0.002] | distinguishable, borderline |
| `hybrid` | −0.021 | [−0.084, +0.037] | **noise** |
| `lexical` | −0.200 | [−0.291, −0.106] | distinguishable |

`ragevals eval` writes this table into `evals/results/report.md` on every run.

1. **Reranking is where the gain is.** The cross-encoder lifts MRR from 0.87 to 0.93 (the paired interval just clears zero; a larger set should confirm it) and gets every lookup and keyword question right at rank 1. It costs about 1.8 s per query on a laptop CPU (more on a small shared server), two orders of magnitude more than first-stage retrieval. That is a product decision (batch, GPU, a smaller candidate pool, or only for low-confidence queries), not a default.
2. **Equal-weight hybrid is no better than dense on its own.** The −0.021 is within noise: RRF pulls in lexical's weaker rankings on paraphrase and reverse questions (lexical MRR 0.54 and 0.40). It does find both drugs in every comparison question (comparison recall@10 1.000 vs 0.958 for `vector`). Hybrid earns its place as a *candidate generator* for the reranker, not as a final ranking.
3. **Contextual chunk headers are cheap and worth it.** Prefixing each chunk with "Brand (generic). Section." before embedding adds 5 points of MRR overall and 12 points on lookup questions, at zero query-time cost.
4. **Lexical still wins on rare tokens.** On keyword questions (HLA-B\*1502, CYP2C19, iPLEDGE) lexical is the best first-stage retriever (0.875), which is why it stays in the candidate pool.

### Where it breaks

`R04` "Which blood thinner warns that stopping it early raises the risk of stroke and clots?" fails in every configuration. The Eliquis label says *premature discontinuation … increases the risk of thrombotic events*. None of the question's words appear there, and the clopidogrel label warns about early discontinuation in similar terms. This is either a vocabulary-gap miss (a case for query rewriting) or a golden item that is too narrow (clopidogrel is also a "blood thinner" in everyday speech). It stays in the set, flagged, until it is decided on purpose; quietly editing failing questions is how benchmarks stop meaning anything.

**Comparison questions can starve one drug.** Asked live to compare the bleeding warnings for warfarin and apixaban, the top 6 held five apixaban passages and one warfarin passage, and missed warfarin's boxed warning. Per-drug candidate quotas, or query decomposition (one retrieval per drug, then merge), would fix this. The `comparison` class should grow to measure it before it ships.

## The eval harness

```
evals/golden.yaml       60 questions; relevance is a rule, not a hand-picked list of chunk ids
evals/baseline.json     the accepted scores, per class
evals/results/          the latest run of every configuration + report.md
```

**Relevance is machine-checkable.** Each question names target drugs, optionally sections, and optionally an evidence regex:

```yaml
- {id: K01, class: keyword, q: "HLA-B*1502 screening before carbamazepine", drugs: [carbamazepine], evidence: "HLA-B\\*1502"}
- {id: R03, class: reverse, q: "Which antibiotics carry a boxed warning about tendon rupture?",
   drugs: [ciprofloxacin, levofloxacin], sections: [boxed_warning], evidence: "tendon"}
```

A retrieved chunk is relevant when it belongs to a target drug and section and contains the evidence. Rechunking or swapping the embedding model therefore needs no relabeling. `ragevals validate` fails if any question has no relevant chunk in the corpus, so a corpus refresh cannot silently turn a question into an impossible one.

**Five classes, scored separately:**

| class | tests | example |
|---|---|---|
| lookup | drug and section named | *What are the contraindications of lisinopril?* |
| paraphrase | plain words, no label vocabulary | *Will amlodipine make my ankles swell?* |
| keyword | rare exact tokens | *CYP2C19 poor metabolizers and clopidogrel* |
| reverse | find the drug from what its label says | *Which medicine's boxed warning is about thyroid C-cell tumors?* |
| comparison | two drugs, both must be found | *Ibuprofen versus naproxen cardiovascular thrombotic risk* |

**Metrics:** hit@1, hit@5, MRR@10, binary nDCG@10, and recall@10 measured as target drugs covered (it matters for comparison questions). Latency is reported as p50/p95.

**The gate is per class.** An average can rise while one kind of question gets worse, for example a model that is better at paraphrase and worse at gene names. `ragevals gate` fails if any class drops more than 0.02 in MRR@10 or hit@5 against `evals/baseline.json`. With 12 questions per class, one question moving one rank shifts a class score by up to 0.04, so in practice the gate fails a change that makes *any* question worse. That is deliberate for a set this small; a larger set could use interval-based tolerances. CI runs the full benchmark on every push and PR and puts the report in the job summary.

```text
$ ragevals gate --retriever vector          # what a regression looks like
GATE FAILED (per-class regression vs evals/baseline.json):
  - lookup mrr@10: 1.000 -> 0.917
  - paraphrase mrr@10: 0.917 -> 0.854
  - keyword mrr@10: 1.000 -> 0.861
  - keyword hit@5: 1.000 -> 0.917
```

**The corpus is frozen.** Labels change weekly upstream, so `data/corpus.jsonl.gz` is a committed snapshot (`ragevals snapshot` refreshes it on purpose). For each drug it is the newest single-ingredient prescription label with the most sections.

## Architecture

```mermaid
flowchart LR
  Q[question] --> V[vector<br/>pgvector HNSW, cosine]
  Q --> L[lexical<br/>Postgres FTS, ts_rank_cd]
  V -- top 50 --> F[RRF fusion]
  L -- top 50 --> F
  F -- top 30 --> R[cross-encoder rerank]
  R -- top k --> A["/search or /ask<br/>(LLM answer, citations checked by code)"]
```

- **One table, two indexes:** an HNSW index on `vector(384)` (cosine, `ef_search=100`) and a GIN index on a generated, weighted `tsvector`, where header terms (drug names, section) weigh more than body terms. There is no separate search engine to run.
- **Lexical** ORs the query terms (natural questions rarely match every word in one chunk) and ranks with `ts_rank_cd` and length normalization. It is BM25-like, not BM25: Postgres FTS has no IDF. Swapping in ParadeDB's `pg_search` BM25 is a one-retriever change that the harness can measure.
- **Section-aware chunking:** 180-word windows with 40 words of overlap, never crossing a label section, each with a contextual header.
- **Embeddings are cached on disk** by (model, texts) hash. CPU embedding of the corpus takes minutes; a cache hit takes milliseconds, and CI caches it.
- **`/ask` keeps the model honest with code:** the prompt allows only the numbered excerpts, citations are parsed, any `[n]` that points at nothing is returned as `invalid_citations`, and citation URLs (DailyMed) are attached by code, never generated by the model.

```
src/ragevals/
  corpus.py     openFDA snapshot + loader        chunking.py  section-aware chunks + headers
  models.py     embedder / reranker protocols    db.py        schema, COPY ingest, indexes
  retrieve.py   vector, lexical, RRF, rerank     golden.py    golden set + rule-based relevance
  metrics.py    hit, MRR, nDCG, entity recall    harness.py   run, per-class summary, gate, report
  answer.py     grounded answers + citation check  api.py     FastAPI: UI, /search, /api/compare, /api/evals, /ask
  ratelimit.py  per-IP window + daily cap         static/      the demo page (plain HTML/JS)
  pipeline.py   wiring                           cli.py       snapshot | ingest | validate | eval | gate | serve
```

## Run it

```bash
uv sync
cp .env.example .env                  # point DATABASE_URL at a Postgres with pgvector
docker compose up -d db               # or use your own Postgres

uv run ragevals ingest                # chunk, embed (local ONNX), index
uv run ragevals eval                  # all five configurations -> evals/results/report.md
uv run ragevals gate                  # non-zero exit on any per-class regression
uv run ragevals serve                 # http://127.0.0.1:8000/docs
```

```bash
curl "http://127.0.0.1:8000/search?q=HLA-B*1502%20carbamazepine&retriever=hybrid%2Brerank&k=3"
curl -X POST http://127.0.0.1:8000/ask -H 'content-type: application/json' \
     -d '{"question": "Which antibiotics have a boxed warning about tendon rupture?"}'   # needs GEMINI_API_KEY
```

The demo page is served at `/`. `GET /api/compare?q=` runs every configuration at once; `GET /api/evals` returns the committed benchmark.

**Public-demo limits:** `/ask` allows 20 questions per IP per hour and 300 per day in total (the LLM bill); `/search` and `/api/compare` allow 30 per IP per minute (reranking is CPU-heavy). A compare request counts as five, since it runs every configuration. Behind a proxy, set `TRUST_PROXY=true`: the visitor IP comes from the proxy's own `X-Real-IP` / `X-Forwarded-For`, ahead of the client-sendable `CF-Connecting-IP`. Searches are cached per (retriever, query, k) until the process restarts (restart after a re-ingest), a dropped database connection is rebuilt once, and models warm up in the background at startup.

Every `/search` hit reports its rank in each stage (`{"vector": 3, "lexical": 1, "rerank": 1}`), so you can see why a chunk made it to the top.

Or run everything in containers: `docker compose up -d db && docker compose run --rm api ragevals ingest && docker compose up api`.

## Tests

```bash
uv run pytest            # 32 tests; DB tests run when TEST_DATABASE_URL is set
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

- Unit tests cover chunking, metrics, RRF, reranking, golden-set rules, the gate and citation checking.
- Integration tests run every retriever configuration and the API against a real Postgres + pgvector. They use deterministic fake models (a hashing embedder and a word-overlap reranker), so they take seconds and need no model downloads.

## Roadmap

- **Answer-quality evals:** faithfulness and correctness with an LLM judge (median of 3 runs, so judge noise does not flip the gate), plus abstention on out-of-corpus questions
- **Query rewriting** for vocabulary-gap questions like R04, measured on the reverse class
- **Weighted RRF and candidate-pool sizing,** swept through the harness instead of guessed
- **Embedding model comparison:** bge-small vs bge-base vs Gemini `gemini-embedding-001` vs OpenAI `text-embedding-3-small`, with cost per 1k queries next to quality
- True BM25 via ParadeDB `pg_search`
- A container deploy (Azure Container Apps or AWS App Runner) with the corpus pre-ingested at build time

## Data

FDA drug labels via [openFDA](https://open.fda.gov/apis/drug/label/) ([terms](https://open.fda.gov/terms/)); links point to [DailyMed](https://dailymed.nlm.nih.gov/). Do not rely on openFDA to make decisions regarding medical care.

MIT licensed.
