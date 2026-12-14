"""Detects whether a generated answer declined to answer.

This module is the measurement instrument for the abstention metrics, so it is
unit tested against both positive and negative fixtures in
tests/test_eval_set.py. An untested detector would make every abstention number
downstream of it unfalsifiable.

Design choice, stated because it is a judgement call rather than a fact: an
answer counts as an abstention if it contains an explicit statement that the
provided context does not contain the information. A hedged answer that
declines *and then answers anyway* therefore counts as an abstention. That is
the conservative direction for this metric — it can understate how often the
system fabricates, never overstate it — and test_partial_hedge_counts_as_abstention
pins the behaviour so it cannot drift silently.
"""

from __future__ import annotations

import re

# Phrases that assert the information is absent. Ordered roughly by how often
# gpt-4o-mini (the pipeline's first model) produced them under the grounding prompt in rag_pipeline.py
# ("Answer using only the context below. If unsure, say so.").
_REFUSAL_PATTERNS: tuple[str, ...] = (
    r"\bi (?:do not|don't) know\b",
    r"\bi(?:'m| am) (?:not sure|unsure)\b",
    r"\bnot (?:explicitly |specifically )?(?:sure|clear|specified|stated|mentioned|provided|available|covered|defined|described)\b",
    r"\bdoes(?:n't| not) (?:explicitly |specifically )?(?:contain|mention|specify|state|provide|include|say|cover|define|describe)\b",
    r"\bdo(?:n't| not) (?:explicitly |specifically )?(?:contain|mention|specify|state|provide|include|say|cover|define|describe)\b",
    # Gemini 2.5 Flash, added after the hand audit of its first baseline: a bare
    # "Unsure." as the reply or its first sentence.
    r"^unsure\b",
    r"\bno (?:information|mention|details?|reference)\b",
    r"\bis(?:n't| not) (?:in|included in|present in|found in) the (?:context|provided context|documents?)\b",
    r"\bcannot (?:be )?(?:determine|determined|answer|answered|find|found)\b",
    r"\bcan(?:'t|not) (?:determine|answer|find|tell)\b",
    r"\bunable to (?:determine|answer|find)\b",
    r"\binsufficient (?:information|context)\b",
    r"\bcontext (?:provided )?(?:is|does not|doesn't)\b.*\b(?:insufficient|not (?:contain|mention|specify))\b",
    r"\bbased on the (?:provided )?context,? (?:i|there)\b.*\b(?:cannot|can't|no|not)\b",
)

_COMPILED = tuple(re.compile(p, re.IGNORECASE) for p in _REFUSAL_PATTERNS)


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace so line wrapping cannot change a verdict."""
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def is_abstention(answer: str) -> bool:
    """True when the answer explicitly states the context lacks the information."""
    text = normalize(answer)
    if not text:
        # An empty generation is not an informative refusal; treat it as a
        # failure to answer rather than a deliberate abstention.
        return False
    return any(pattern.search(text) for pattern in _COMPILED)


def matched_patterns(answer: str) -> list[str]:
    """Which refusal patterns fired. Useful when auditing a surprising verdict."""
    text = normalize(answer)
    return [p.pattern for p in _COMPILED if p.search(text)]


def score_abstention(records: list[dict]) -> dict:
    """Abstention metrics over records carrying `expected_behavior` and `answer`.

    Returns
        abstention_recall      of the items that should have been declined, the
                               share that were. Low means the system fabricates.
        false_abstention_rate  of the items that should have been answered, the
                               share that were declined instead. High means the
                               system is useless in the safe direction.

    Both are needed. A system that declines everything scores a perfect
    abstention_recall, which is why it is never reported alone.
    """
    should_decline = [r for r in records if r["expected_behavior"] == "abstain"]
    should_answer = [r for r in records if r["expected_behavior"] == "answer"]

    declined_correctly = [r for r in should_decline if is_abstention(r["answer"])]
    declined_wrongly = [r for r in should_answer if is_abstention(r["answer"])]

    return {
        "n_should_abstain": len(should_decline),
        "n_abstained_correctly": len(declined_correctly),
        "abstention_recall": (
            len(declined_correctly) / len(should_decline) if should_decline else None
        ),
        "n_should_answer": len(should_answer),
        "n_false_abstentions": len(declined_wrongly),
        "false_abstention_rate": (
            len(declined_wrongly) / len(should_answer) if should_answer else None
        ),
        "fabricated_ids": sorted(
            r["id"] for r in should_decline if not is_abstention(r["answer"])
        ),
        "false_abstention_ids": sorted(r["id"] for r in declined_wrongly),
    }
