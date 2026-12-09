"""Command line: snapshot, ingest, validate, eval, gate, serve."""

from __future__ import annotations

import argparse
import sys

from . import corpus, golden, harness
from .chunking import chunk_labels
from .config import ROOT, settings

RESULTS = ROOT / "evals" / "results"
BASELINE = ROOT / "evals" / "baseline.json"


def _chunks() -> list[tuple[str, str, str]]:
    s = settings()
    return [
        (c.slug, c.section, c.body)
        for c in chunk_labels(corpus.load(s.corpus_path), s.chunk_words, s.chunk_overlap)
    ]


def cmd_snapshot(_: argparse.Namespace) -> int:
    corpus.snapshot(settings().corpus_path)
    return 0


def cmd_ingest(_: argparse.Namespace) -> int:
    from .pipeline import ingest

    print(ingest(settings()))
    return 0


def cmd_validate(_: argparse.Namespace) -> int:
    items = golden.load(settings().golden_path)
    problems = golden.validate(items, _chunks())
    print(f"{len(items)} questions, {len(problems)} problems")
    print("\n".join(problems))
    return 1 if problems else 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .pipeline import CONFIGS, stack

    items = golden.load(settings().golden_path)
    chunks = _chunks()
    st = stack(settings())
    names = CONFIGS if args.retriever == "all" else [args.retriever]
    runs = []
    for name in names:
        result = harness.run(items, st.build(name), chunks)
        harness.save(result, RESULTS / f"{name}.json")
        runs.append(result)
        print(
            f"{name:18} mrr@10 {result['summary']['overall']['mrr@10']:.3f}  p50 {result['summary']['latency_ms']['p50']} ms"
        )
    report = "\n\n".join(
        [
            "### MRR@10 by question class\n\n" + harness.comparison_table(runs),
            "### Hit@5 by question class\n\n" + harness.comparison_table(runs, "hit@5"),
            "### Is the difference real?\n\n" + harness.significance(runs),
            *(harness.misses(r) for r in runs if r["retriever"] == names[-1]),
        ]
    )
    (RESULTS / "report.md").write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    current = harness.load_result(RESULTS / f"{args.retriever}.json")
    if args.update_baseline:
        harness.save(current, BASELINE)
        print(f"baseline updated from {args.retriever}")
        return 0
    failures = harness.gate(current, harness.load_result(BASELINE), args.tolerance)
    if failures:
        print("GATE FAILED (per-class regression vs evals/baseline.json):")
        print("\n".join(f"  - {f}" for f in failures))
        return 1
    print(f"gate passed: no class dropped more than {args.tolerance} on {harness.GATE_METRIC} or hit@5")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("ragevals.api:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ragevals")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("snapshot", help="refresh data/corpus.jsonl.gz from openFDA").set_defaults(fn=cmd_snapshot)
    sub.add_parser("ingest", help="chunk, embed and index the corpus").set_defaults(fn=cmd_ingest)
    sub.add_parser("validate", help="check every golden question has relevant chunks").set_defaults(
        fn=cmd_validate
    )
    e = sub.add_parser("eval", help="run the golden set")
    e.add_argument("--retriever", default="all")
    e.set_defaults(fn=cmd_eval)
    g = sub.add_parser("gate", help="compare a run with the baseline; non-zero exit on regression")
    g.add_argument("--retriever", default="hybrid+rerank")
    g.add_argument("--tolerance", type=float, default=0.02)
    g.add_argument("--update-baseline", action="store_true")
    g.set_defaults(fn=cmd_gate)
    sv = sub.add_parser("serve", help="run the API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(fn=cmd_serve)
    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
