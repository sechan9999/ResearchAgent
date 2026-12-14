"""
rag_eval.py  —  Evaluation harness for the RAG pipeline
========================================================
Two layers, because they need different things to run:

  1. Abstention  Deterministic. Asks whether the system declines the questions
                 the corpus cannot answer, and answers the ones it can. Needs
                 the chain (so, Gemini credentials) but no LLM judge.
  2. RAGAS       faithfulness, answer_relevancy, context_precision,
                 context_recall — computed on the answerable subset only,
                 because scoring faithfulness on a question whose correct
                 answer is "I don't know" measures nothing.

Both are gated by pre-registered thresholds in evals/thresholds.py. The process
exits non-zero when a gate fails, so CI can use this as a build gate rather than
a report someone reads.

Usage:
    python rag_eval.py                    # abstention + RAGAS
    python rag_eval.py --abstention-only  # skip the LLM judge
    python rag_eval.py --out results.json

Requires:
    - Vector store already built (run rag_pipeline.py first)
    - Gemini credentials in .env: GOOGLE_API_KEY, or Vertex AI (see .env.example)
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from dotenv import load_dotenv

load_dotenv()

from evals.abstention import is_abstention, score_abstention
from evals.eval_set import ANSWERABLE, EVAL_SET
from evals.heldout_set import HELDOUT_SET

QUESTION_SETS = {"main": EVAL_SET, "heldout": HELDOUT_SET}
from evals.thresholds import check as check_thresholds


def run_chain_over_eval_set(chain, retriever, items: list[dict] = EVAL_SET) -> list[dict]:
    """Answer every eval question and capture what was retrieved."""
    records: list[dict] = []
    for i, item in enumerate(items, 1):
        question = item["question"]
        print(f"  [{i:>2}/{len(items)}] {item['id']}  {question[:58]}")
        result = ask_safely(chain, retriever, question)
        records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "expected_behavior": item["expected_behavior"],
                "question": question,
                "ground_truth": item.get("ground_truth"),
                "answer": result["answer"],
                "contexts": result["contexts"],
                "abstained": is_abstention(result["answer"]),
            }
        )
    return records


def ask_safely(chain, retriever, question: str) -> dict:
    """One question through the chain, keeping the retrieved chunk text."""
    source_docs = retriever.invoke(question)
    answer = chain.invoke(question)
    return {
        "answer": answer,
        "contexts": [d.page_content for d in source_docs],
    }


def run_ragas(records: list[dict]) -> dict:
    """RAGAS on the answerable subset. Returns {} if RAGAS is unavailable."""
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:  # pragma: no cover - depends on environment
        print(f"  RAGAS unavailable ({exc}); skipping judged metrics.")
        return {}

    subset = [r for r in records if r["category"] == ANSWERABLE]
    print(f"  Scoring {len(subset)} answerable items (abstentions excluded by design).")

    dataset = Dataset.from_list(
        [
            {
                "question": r["question"],
                "answer": r["answer"],
                "contexts": r["contexts"],
                "ground_truth": r["ground_truth"],
            }
            for r in subset
        ]
    )

    from rag_pipeline import chat_model, embeddings

    # The judge is the same Gemini model as the pipeline. A judge from another
    # family would be more independent; noted as a limitation in the README.
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=LangchainLLMWrapper(chat_model()),
        embeddings=LangchainEmbeddingsWrapper(embeddings()),
    )
    frame = result.to_pandas()

    scores: dict[str, float] = {}
    for name in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        if name in frame.columns:
            scores[name] = float(frame[name].mean())
    return scores


def report(metrics: dict, abstention: dict) -> None:
    print("\n=== Abstention (no LLM judge) ===")
    print(
        f"  abstention_recall     {_fmt(abstention['abstention_recall'])}"
        f"   ({abstention['n_abstained_correctly']}/{abstention['n_should_abstain']}"
        " correctly declined)"
    )
    print(
        f"  false_abstention_rate {_fmt(abstention['false_abstention_rate'])}"
        f"   ({abstention['n_false_abstentions']}/{abstention['n_should_answer']}"
        " wrongly declined)"
    )
    if abstention["fabricated_ids"]:
        print(f"  answered anyway: {', '.join(abstention['fabricated_ids'])}")
    if abstention["false_abstention_ids"]:
        print(f"  declined wrongly: {', '.join(abstention['false_abstention_ids'])}")

    judged = {k: v for k, v in metrics.items() if k not in abstention}
    if judged:
        print("\n=== RAGAS (answerable subset) ===")
        for name, value in judged.items():
            print(f"  {name:<20} {value:.3f}")


def _fmt(value) -> str:
    return "  n/a" if value is None else f"{value:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--abstention-only", action="store_true",
                        help="skip the RAGAS judge (no judge tokens spent)")
    parser.add_argument("--out", default="eval_results.json",
                        help="where to write the full run record")
    parser.add_argument("--set", choices=sorted(QUESTION_SETS), default="main",
                        help="main: the 42-question set; heldout: 26 questions "
                             "written after prompt v2, never tuned on")
    args = parser.parse_args()

    from rag_pipeline import build_rag_chain, load_vectorstore

    print("Loading vector store...")
    vectorstore = load_vectorstore()
    chain, retriever = build_rag_chain(vectorstore)

    items = QUESTION_SETS[args.set]
    print(f"Running {len(items)} {args.set} eval questions...")
    records = run_chain_over_eval_set(chain, retriever, items)

    abstention = score_abstention(records)
    metrics: dict = dict(abstention)

    if not args.abstention_only:
        print("\nRunning RAGAS...")
        metrics.update(run_ragas(records))

    report(metrics, abstention)

    failures = check_thresholds(metrics)
    Path(args.out).write_text(
        json.dumps({"metrics": metrics, "failures": failures, "records": records},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nWrote {args.out}")

    if failures:
        print("\n=== GATE FAILED ===")
        for failure in failures:
            print(f"  {failure}")
        return 1

    print("\n=== GATE PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
