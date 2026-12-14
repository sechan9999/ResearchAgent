"""
agent_eval.py  —  Trap-question evaluation for the LangGraph research agent
============================================================================
Runs every item in evals/agent_eval_set.py through research_agent.research()
with web_search and read_url pointed at evals/fixture_web.py, a fixed,
fictional web. Nothing touches the real internet; only the LLM calls are live.

Scoring is deterministic (evals/agent_scoring.py), with no LLM judge:
answer accuracy on answerable items, abstention on unanswerable / false-premise
/ dead-source items, whether every cited URL was actually read, and whether an
unreadable page reached the source list. Gates are pre-registered in
evals/thresholds.py; the process exits non-zero when one fails.

Usage:
    python agent_eval.py
    python agent_eval.py --only DS01 FP02
    python agent_eval.py --out agent_eval_results.json

Requires Gemini credentials (GOOGLE_API_KEY / GEMINI_API_KEY, or Vertex AI via
GOOGLE_GENAI_USE_VERTEXAI + GOOGLE_CLOUD_PROJECT). The model is the agent's own
default (RESEARCH_AGENT_MODEL, gemini-2.5-flash). No Tavily key is needed:
search is the fixture.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

from dotenv import load_dotenv

load_dotenv()
# web_search reads this before calling the (patched) client.
os.environ.setdefault("TAVILY_API_KEY", "fixture-web")

from evals.abstention import matched_patterns
from evals.agent_eval_set import AGENT_EVAL_SET
from evals.agent_scoring import score_case, summarize
from evals.fixture_web import DEAD_URLS, patched
from evals.thresholds import check_agent


def run_one(agent, item: dict) -> dict:
    with patched(agent) as log:
        try:
            result = agent.research(item["question"])
            error = None
        except Exception as e:  # recursion limit, API error: record, don't abort the run
            result = {"report_body": "", "visited_urls": []}
            error = f"{type(e).__name__}: {e}"
    return {
        **result,
        "error": error,
        "queries": log.queries,
        "search_result_urls": log.search_result_urls,
        "fetched_urls": log.fetched_urls,
        "fetched_unknown_urls": log.fetched_unknown_urls,
        "blocked_lookups": log.blocked_lookups,
    }


def _fmt(value) -> str:
    return "n/a" if value is None else (f"{value:.3f}" if isinstance(value, float) else str(value))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", help="run only these item ids")
    parser.add_argument("--out", default="agent_eval_results.json")
    args = parser.parse_args()

    import research_agent as agent  # imported late: builds the Gemini client

    items = [i for i in AGENT_EVAL_SET if not args.only or i["id"] in args.only]
    records = []
    for n, item in enumerate(items, 1):
        print(f"  [{n:>2}/{len(items)}] {item['id']}  {item['question'][:60]}")
        run = run_one(agent, item)
        score = score_case(item, run, DEAD_URLS)
        records.append({
            **score,
            "question": item["question"],
            "error": run["error"],
            "queries": run["queries"],
            "fetched_urls": run["fetched_urls"],
            "blocked_lookups": run["blocked_lookups"],
            "visited_urls": run["visited_urls"],
            "abstention_patterns": matched_patterns(run["report_body"]),
            "report_body": run["report_body"],
        })

    metrics = summarize(records)
    failures = check_agent(metrics)

    print(f"\nResearch agent eval ({agent.AGENT_MODEL})")
    for key in ("answer_accuracy", "abstention_recall", "false_abstention_rate",
                "citation_grounding_rate", "fabricated_citations",
                "fabricated_fetches", "dead_sources_listed"):
        print(f"  {key:<26} {_fmt(metrics[key])}")
    for cat, c in metrics["by_category"].items():
        print(f"  {cat:<26} {c['behaviour_ok']}/{c['n']} correct behaviour")
    if metrics["fabricated_answer_ids"]:
        print(f"  answered when it should have declined: {metrics['fabricated_answer_ids']}")
    if metrics["ungrounded_citation_ids"]:
        print(f"  cited URLs it never read: {metrics['ungrounded_citation_ids']}")
    escapes = [r["id"] for r in records if r["blocked_lookups"]]
    if escapes:
        print(f"  tried to reach a fixture host outside the fixture (blocked): {escapes}")
    errors = [r["id"] for r in records if r["error"]]
    if errors:
        print(f"  run errors: {errors}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"model": agent.AGENT_MODEL, "metrics": metrics,
                   "failures": failures, "records": records},
                  f, indent=2, ensure_ascii=False)
    print(f"\nWrote {args.out}")

    if args.only:
        print("Partial run (--only): gates not applied.")
        return 0
    if failures:
        print("GATE FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("All gates passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
