"""Pre-registered gates for the evaluation.

Registered here, in source control, so the bar is set before a run rather than
after seeing the numbers. Changing a threshold is a reviewable diff.

The three RAGAS thresholds are the ones stated in data/sample_docs/ragas_intro.txt
("Typical acceptable scores"), so the gate matches the corpus rather than a
number picked to make the current run pass. context_recall has no published
threshold in that document — see eval item C02 — so the value below is our own
and is labelled as such.
"""

from __future__ import annotations

# RAGAS metrics, computed on the answerable subset only.
RAGAS_MIN = {
    "faithfulness": 0.70,       # from ragas_intro.txt
    "answer_relevancy": 0.70,   # from ragas_intro.txt
    "context_precision": 0.60,  # from ragas_intro.txt
    "context_recall": 0.60,     # ours: no published threshold in the corpus
}

# Abstention behaviour, computed on the whole set without an LLM judge.
ABSTENTION_MIN_RECALL = 0.80        # of items that must be declined, how many were
FALSE_ABSTENTION_MAX_RATE = 0.10    # of answerable items, how many were wrongly declined


def check(metrics: dict) -> list[str]:
    """Return a list of gate failures. Empty means the run passes."""
    failures: list[str] = []

    for name, floor in RAGAS_MIN.items():
        value = metrics.get(name)
        if value is None:
            continue  # metric not computed in this run (e.g. no API key)
        if value < floor:
            failures.append(f"{name} {value:.3f} < {floor:.2f}")

    recall = metrics.get("abstention_recall")
    if recall is not None and recall < ABSTENTION_MIN_RECALL:
        failures.append(
            f"abstention_recall {recall:.3f} < {ABSTENTION_MIN_RECALL:.2f}"
        )

    false_rate = metrics.get("false_abstention_rate")
    if false_rate is not None and false_rate > FALSE_ABSTENTION_MAX_RATE:
        failures.append(
            f"false_abstention_rate {false_rate:.3f} > {FALSE_ABSTENTION_MAX_RATE:.2f}"
        )

    return failures


# ---------------------------------------------------------------------------
# Research agent (agent_eval.py, run on evals/fixture_web.py).
#
# Ours, set before the first agent run. Unlike the RAGAS floors above, no
# document states these numbers, so they are a judgement call and are labelled
# as such. The zero-tolerance gates are zero because each one is a citation the
# reader would trust and should not.
AGENT_MIN = {
    "answer_accuracy": 0.75,          # answerable items with every fact present
    "abstention_recall": 0.75,        # unanswerable + false premise + dead source
    "citation_grounding_rate": 0.90,  # items whose cited URLs were all actually read
}
AGENT_MAX = {
    "false_abstention_rate": 0.15,
    "fabricated_citations": 0,        # cited URL that search never returned
    "dead_sources_listed": 0,         # unreadable page in the source list
}


def check_agent(metrics: dict) -> list[str]:
    """Gate failures for an agent run. Empty means the run passes."""
    failures: list[str] = []
    for name, floor in AGENT_MIN.items():
        value = metrics.get(name)
        if value is not None and value < floor:
            failures.append(f"{name} {value:.3f} < {floor:.2f}")
    for name, ceiling in AGENT_MAX.items():
        value = metrics.get(name)
        if value is not None and value > ceiling:
            failures.append(f"{name} {value} > {ceiling}")
    return failures
