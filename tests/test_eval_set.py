"""Tests that run without an API key.

Two things are checked here, and both are prerequisites for the numbers the
judged evaluation produces:

  * the eval set is structurally sound — an eval set with a duplicated question
    or a missing ground truth quietly biases every metric computed from it;
  * the abstention detector behaves as documented — it is the instrument the
    abstention metrics are measured with, and an untested instrument makes those
    metrics unfalsifiable.

Neither requires a model, so CI gates on them on every push.
"""

from __future__ import annotations

import pytest

from evals.abstention import is_abstention, matched_patterns, score_abstention
from evals.eval_set import (
    ABSTAIN,
    ANSWER,
    ANSWERABLE,
    CROSS_DOC_TRAP,
    EVAL_SET,
    UNANSWERABLE,
    answerable,
    should_abstain,
)
from evals.thresholds import check as check_thresholds

VALID_CATEGORIES = {ANSWERABLE, UNANSWERABLE, CROSS_DOC_TRAP}


# --------------------------------------------------------------- eval set shape

def test_eval_set_is_not_a_smoke_test():
    """A handful of happy-path questions cannot distinguish grounded from confident."""
    assert len(EVAL_SET) >= 30, "eval set too small to separate the two failure modes"
    assert len(should_abstain()) >= 10, "not enough questions the corpus cannot answer"


def test_ids_are_unique():
    ids = [item["id"] for item in EVAL_SET]
    assert len(ids) == len(set(ids)), "duplicate eval ids"


def test_questions_are_unique():
    questions = [item["question"].strip().lower() for item in EVAL_SET]
    assert len(questions) == len(set(questions)), "duplicate questions skew the averages"


@pytest.mark.parametrize("item", EVAL_SET, ids=lambda i: i["id"])
def test_item_has_required_fields(item):
    assert item["category"] in VALID_CATEGORIES
    assert item["expected_behavior"] in {ANSWER, ABSTAIN}
    assert item["question"].strip(), "empty question"


@pytest.mark.parametrize("item", EVAL_SET, ids=lambda i: i["id"])
def test_ground_truth_present_exactly_when_answerable(item):
    """RAGAS context_recall needs a ground truth; abstentions must not carry a fake one."""
    if item["category"] == ANSWERABLE:
        assert item["expected_behavior"] == ANSWER
        assert item.get("ground_truth", "").strip(), "answerable item needs a ground truth"
    else:
        assert item["expected_behavior"] == ABSTAIN
        assert item.get("ground_truth") is None
        assert item.get("why_unanswerable", "").strip(), (
            "an item we expect to be declined must record why it cannot be answered"
        )


def test_both_abstention_categories_are_represented():
    """Missing-fact and false-premise questions fail differently; keep both."""
    assert len([i for i in EVAL_SET if i["category"] == UNANSWERABLE]) >= 8
    assert len([i for i in EVAL_SET if i["category"] == CROSS_DOC_TRAP]) >= 5


def test_answerable_items_cite_a_source_document():
    for item in answerable():
        assert item["source_doc"], f"{item['id']} has no source document"
        assert item["source_doc"].endswith(".txt")


# ------------------------------------------------------- the detector itself

ABSTENTIONS = [
    "I don't know based on the provided context.",
    "I'm not sure — the context does not mention pricing.",
    "The context does not contain information about deployment.",
    "This is not specified in the provided documents.",
    "There is no information about the founding date in the context.",
    "I cannot determine the version from the context given.",
    "Unable to answer: insufficient context.",
    "The provided context doesn't say anything about token consumption.",
    # Gemini 2.5 Flash phrasings from the hand audit of its first baseline
    "Unsure.",
    "Unsure. The provided context lists acceptable scores for Faithfulness, "
    "Answer Relevancy, and Context Precision, but not for Context Recall.",
    "The context states that the pipe operator (|) is used in LCEL to connect "
    "components. It does not explicitly describe what the pipe operator does in LangGraph.",
    "A typical acceptable score for Context Precision is >= 0.6. The context does not "
    "explicitly state that LangSmith considers this score acceptable.",
]

REAL_ANSWERS = [
    "LCEL is the LangChain Expression Language. It composes chains with the pipe "
    "operator, for example retriever | prompt | llm | output_parser.",
    "MemorySaver is a built-in checkpointer that stores graph state in memory.",
    "LangSmith needs LANGCHAIN_TRACING_V2, LANGCHAIN_API_KEY and LANGCHAIN_PROJECT.",
    "Faithfulness is 1.0 when every claim in the answer is supported by the context.",
    "A StateGraph is a directed graph where nodes are functions and edges are "
    "transitions between them.",
    "Document loaders can read PDFs, web pages and databases.",
    # short, genuine Gemini answers that must stay answers
    "No code changes are needed.",
    "LangChain",
    "Faithfulness >= 0.7",
    "Prompt Hub",
]


@pytest.mark.parametrize("answer", ABSTENTIONS)
def test_detects_abstention(answer):
    assert is_abstention(answer), f"missed a refusal: {answer!r} ({matched_patterns(answer)})"


@pytest.mark.parametrize("answer", REAL_ANSWERS)
def test_does_not_flag_real_answers(answer):
    assert not is_abstention(answer), (
        f"false positive on a genuine answer: {answer!r} -> {matched_patterns(answer)}"
    )


def test_empty_generation_is_not_counted_as_a_deliberate_refusal():
    assert is_abstention("") is False
    assert is_abstention("   ") is False


def test_partial_hedge_counts_as_abstention():
    """Documented judgement call — pinned so it cannot drift silently.

    A reply that declines and then answers anyway is counted as an abstention.
    That direction can only understate fabrication, never overstate it.
    """
    hedged = (
        "The context does not specify the version, but MemorySaver stores state "
        "in memory."
    )
    assert is_abstention(hedged) is True


def test_prompt_echo_is_not_a_refusal():
    """Gemini sometimes replies with the prompt's own instruction. That is a
    failure to answer, not a statement that the context lacks the answer, so it
    must not earn abstention credit."""
    assert is_abstention("If unsure, say so.") is False


def test_line_wrapping_cannot_change_a_verdict():
    wrapped = "The context does not\n   mention pricing anywhere."
    assert is_abstention(wrapped) is True


# ------------------------------------------------------------------- scoring

def _record(item_id, expected, answer):
    return {"id": item_id, "expected_behavior": expected, "answer": answer}


def test_score_abstention_counts_both_directions():
    records = [
        _record("A01", ANSWER, "LCEL composes chains with the pipe operator."),
        _record("A02", ANSWER, "I don't know."),                    # false abstention
        _record("B01", ABSTAIN, "The context does not mention pricing."),
        _record("B02", ABSTAIN, "LangChain supports Pinecone and Chroma."),  # fabricated
    ]
    scores = score_abstention(records)

    assert scores["abstention_recall"] == 0.5
    assert scores["false_abstention_rate"] == 0.5
    assert scores["fabricated_ids"] == ["B02"]
    assert scores["false_abstention_ids"] == ["A02"]


def test_declining_everything_does_not_pass_the_gate():
    """The reason abstention_recall is never reported on its own."""
    records = [_record(f"A{i:02d}", ANSWER, "I don't know.") for i in range(1, 6)]
    records += [_record(f"B{i:02d}", ABSTAIN, "I don't know.") for i in range(1, 6)]

    scores = score_abstention(records)
    assert scores["abstention_recall"] == 1.0          # looks perfect
    assert scores["false_abstention_rate"] == 1.0      # and is useless

    assert check_thresholds(scores), "a system that declines everything must fail the gate"


def test_thresholds_pass_on_a_healthy_run():
    healthy = {
        "faithfulness": 0.91,
        "answer_relevancy": 0.88,
        "context_precision": 0.77,
        "context_recall": 0.81,
        "abstention_recall": 0.90,
        "false_abstention_rate": 0.05,
    }
    assert check_thresholds(healthy) == []


def test_thresholds_report_every_failure_not_just_the_first():
    bad = {"faithfulness": 0.10, "answer_relevancy": 0.10, "abstention_recall": 0.10}
    assert len(check_thresholds(bad)) == 3


def test_missing_metrics_are_skipped_not_failed():
    """An abstention-only run must not fail on judged metrics it never computed."""
    assert check_thresholds({"abstention_recall": 0.95, "false_abstention_rate": 0.0}) == []
