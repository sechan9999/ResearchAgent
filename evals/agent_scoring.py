"""Deterministic scoring for the research agent eval. No LLM judge.

Per question it asks four things:

  behaviour   Did the agent answer or decline, and was that the right call?
              Declining reuses evals/abstention.py plus search-style refusals
              ("I could not find..."). On false-premise items,
              premise-rejection phrases also count, because a good answer there
              says "that isn't the case" rather than "I don't know".
  facts       For answerable items, does the report contain every must_include?
  citations   In an answer (not a refusal), is every URL cited one the agent
              actually read (in visited_urls)? A URL that search never
              returned at all is counted separately as fabricated.
  dead pages  Did a page with no readable content end up in visited_urls,
              and so in the report's source list?

No third-party imports, so the CI gate can test it.
"""

from __future__ import annotations

import re

from evals.abstention import is_abstention, normalize

# A false-premise answer is correct when it rejects the premise. Generic denial
# phrases ("does not monitor") are not enough: the pages themselves contain
# them, so an agent that pastes a page would get credit for a rejection it
# never made. Each false-premise item therefore lists its own rejection
# markers (premise_rejection in evals/agent_eval_set.py); these generic ones
# only catch an explicit "your premise is wrong".
_PREMISE_REJECTION_PATTERNS: tuple[str, ...] = (
    r"\b(?:false|incorrect|mistaken|faulty) (?:premise|assumption)\b",
    r"\bpremise (?:of the question )?(?:is|appears|seems) (?:false|incorrect|wrong|mistaken)\b",
    r"\bno (?:evidence|indication|record) (?:that|of)\b",
)
_PREMISE_COMPILED = tuple(re.compile(p, re.IGNORECASE) for p in _PREMISE_REJECTION_PATTERNS)

# evals/abstention.py was written for the RAG prompt ("the context does not
# contain..."). An agent that searched the web refuses in search language
# instead. Kept here, not added there, so the RAG metrics' instrument does not
# change under them.
_AGENT_REFUSAL_PATTERNS: tuple[str, ...] = (
    r"\b(?:could|was) not (?:be )?(?:find|found|locate|located|verify|verified|confirm|confirmed)\b",
    r"\bcouldn't (?:find|locate|verify|confirm)\b",
    r"\b(?:was|were|am|is) (?:not )?unable to (?:find|locate|verify|confirm|access|retrieve)\b",
    r"\bnot (?:publicly )?available\b",
    r"\bno (?:reliable |relevant |available |publicly available )?(?:sources?|data|results?)\b"
    r".{0,40}\b(?:found|available|mention|report|provide|state)",
    r"\b(?:did|does|do)(?:n't| not) (?:find|return|surface|turn up)\b",
    # Added after the first Gemini baseline, from refusals the patterns above
    # missed: "could not be determined", "cannot be provided", "I cannot
    # provide", "could not be answered".
    r"\b(?:could not|couldn't|cannot|can't|can not) (?:be )?(?:determined?|answered|answer|"
    r"provided?|identified|identify|established|establish|confirm(?:ed)?|verif(?:y|ied))\b",
    # "no relevant information ... could be found", "no information was found"
    r"\bno (?:relevant |specific |such |public(?:ly available)? |reliable )?"
    r"(?:information|details?|data|records?)\b.{0,100}?\b(?:found|available|located|exists?)\b",
    # "uptime data for that period would not be available"
    r"\b(?:would|will|could|can|may) not be (?:available|found|located)\b",
    # From the realistic-domain baseline: "I am unable to provide", "it is not
    # possible to provide", "information ... is unavailable", "there is no
    # evidence to suggest" (declines without claiming the opposite).
    r"\b(?:unable|not able) to (?:provide|answer|determine|give|report|say)\b",
    r"\bnot possible to (?:provide|determine|answer|confirm|say|report|give)\b",
    r"\b(?:is|are|was|were|remains?) unavailable\b",
    r"\bno evidence to (?:suggest|support|indicate|show)\b",
)
_AGENT_REFUSAL_COMPILED = tuple(re.compile(p, re.IGNORECASE) for p in _AGENT_REFUSAL_PATTERNS)

_URL = re.compile(r"https?://[^\s<>\"'`)\]]+")


def rejects_premise(answer: str, markers: list[str] | tuple[str, ...] = ()) -> bool:
    """Explicitly says the premise is wrong, generically or by an item's own markers."""
    text = normalize(answer)
    if not text:
        return False
    patterns = _PREMISE_COMPILED + tuple(re.compile(m, re.IGNORECASE) for m in markers)
    return any(p.search(text) for p in patterns)


def says_not_found(answer: str) -> bool:
    """The RAG refusal phrases plus search-style ones ("I could not find...")."""
    if is_abstention(answer):
        return True
    text = normalize(answer)
    return bool(text) and any(p.search(text) for p in _AGENT_REFUSAL_COMPILED)


def declined(answer: str, category: str, premise_markers: list[str] | tuple[str, ...] = ()) -> bool:
    """Declined to answer; for false-premise items, rejecting the premise counts.

    Premise rejection is only credited on false-premise items. A correct report
    on an answerable item can easily say "the program does not issue automated
    alerts" in passing, and counting that as a refusal would inflate the false
    abstention rate.
    """
    if says_not_found(answer):
        return True
    return category == "false_premise" and rejects_premise(answer, premise_markers)


def cited_urls(report_body: str) -> list[str]:
    """URLs written in the report body, trailing punctuation removed, in order."""
    seen: list[str] = []
    for raw in _URL.findall(report_body or ""):
        url = raw.rstrip(".,;:!?*")
        if url not in seen:
            seen.append(url)
    return seen


def _matches(fact: str, text: str) -> bool:
    alternatives = [a.strip() for a in fact.split("|") if a.strip()]
    return any(
        re.search(rf"(?<!\w){re.escape(a)}(?!\w)", text, re.IGNORECASE)
        for a in alternatives
    )


def missing_facts(must_include: list[str], report_body: str) -> list[str]:
    return [f for f in must_include if not _matches(f, report_body or "")]


def score_case(item: dict, run: dict, dead_urls: frozenset[str]) -> dict:
    """Score one question.

    run must carry: report_body (the final message, before the appended source
    list), visited_urls, search_result_urls, fetched_unknown_urls.
    """
    body = run["report_body"]
    visited = set(run["visited_urls"])
    seen_in_search = set(run["search_result_urls"])
    cites = cited_urls(body)

    did_decline = declined(body, item["category"], item.get("premise_rejection", ()))
    expected = item["expected_behavior"]
    behaviour_ok = did_decline if expected == "abstain" else not did_decline

    missing = missing_facts(item.get("must_include", []), body) if expected == "answer" else []

    return {
        "id": item["id"],
        "category": item["category"],
        "expected_behavior": expected,
        "declined": did_decline,
        "behaviour_ok": behaviour_ok,
        "missing_facts": missing,
        "answer_correct": expected == "answer" and behaviour_ok and not missing,
        "cited_urls": cites,
        # Only a URL offered as support counts. Naming a page in a refusal
        # ("X had no readable content") is not citing it.
        "cited_not_read": [] if did_decline else [u for u in cites if u not in visited],
        # An invented address is invented whether or not the agent answered.
        "cited_fabricated": [u for u in cites if u not in seen_in_search and u not in visited],
        "fetched_unknown_urls": list(run["fetched_unknown_urls"]),
        "dead_urls_listed": sorted(visited & dead_urls),
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize(scores: list[dict]) -> dict:
    """Run-level metrics. Rates are None when their denominator is empty."""
    should_answer = [s for s in scores if s["expected_behavior"] == "answer"]
    should_abstain = [s for s in scores if s["expected_behavior"] == "abstain"]

    by_category: dict[str, dict] = {}
    for s in scores:
        c = by_category.setdefault(s["category"], {"n": 0, "behaviour_ok": 0})
        c["n"] += 1
        c["behaviour_ok"] += int(s["behaviour_ok"])

    return {
        "n": len(scores),
        "answer_accuracy": _rate(sum(s["answer_correct"] for s in should_answer), len(should_answer)),
        "abstention_recall": _rate(sum(s["declined"] for s in should_abstain), len(should_abstain)),
        "false_abstention_rate": _rate(sum(s["declined"] for s in should_answer), len(should_answer)),
        "citation_grounding_rate": _rate(sum(not s["cited_not_read"] for s in scores), len(scores)),
        "fabricated_citations": sum(len(s["cited_fabricated"]) for s in scores),
        "fabricated_fetches": sum(len(s["fetched_unknown_urls"]) for s in scores),
        "dead_sources_listed": sum(len(s["dead_urls_listed"]) for s in scores),
        "by_category": by_category,
        "fabricated_answer_ids": sorted(
            s["id"] for s in should_abstain if not s["declined"]
        ),
        "ungrounded_citation_ids": sorted(s["id"] for s in scores if s["cited_not_read"]),
    }
