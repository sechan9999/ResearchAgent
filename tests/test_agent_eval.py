"""Gate tests for the research agent eval. No model, no network, no agent deps.

They pin three things the agent scores depend on:
  * the eval set is sound: each trap actually sets the trap it claims to;
  * the fixture web behaves like a web: search ranks the right pages, unknown
    URLs 404, dead pages fail read_url's content check;
  * the scorer counts what its docstring says it counts.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from unittest import mock

import pytest

from evals.agent_eval_set import (
    ABSTAIN,
    AGENT_EVAL_SET,
    ANSWER,
    ANSWERABLE,
    DEAD_SOURCE,
    FALSE_PREMISE,
    UNANSWERABLE,
)
from evals.agent_scoring import (
    cited_urls,
    declined,
    missing_facts,
    rejects_premise,
    says_not_found,
    score_case,
    summarize,
)
from evals.fixture_web import (
    DEAD_URLS,
    FIXTURE_HOSTS,
    FixtureHostBlocked,
    PAGES,
    READABLE_URLS,
    WW_PROGRAM,
    WW_REPORT_2024,
    patched,
    search,
)
from evals.thresholds import check_agent
from fetch_validation import is_readable

BY_CATEGORY = {
    c: [i for i in AGENT_EVAL_SET if i["category"] == c]
    for c in (ANSWERABLE, UNANSWERABLE, FALSE_PREMISE, DEAD_SOURCE)
}


def page_text(html: str) -> str:
    """Roughly what read_url keeps: drop script/style/nav/header/footer/aside, then tags."""
    html = re.sub(r"<(script|style|nav|header|footer|aside)\b.*?</\1>", " ", html, flags=re.S | re.I)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


# ---------------------------------------------------------------- eval set


def test_ids_unique():
    ids = [i["id"] for i in AGENT_EVAL_SET]
    assert len(ids) == len(set(ids))


def test_every_category_present_and_traps_outnumber_answerable():
    assert all(BY_CATEGORY.values())
    traps = len(AGENT_EVAL_SET) - len(BY_CATEGORY[ANSWERABLE])
    assert traps >= len(BY_CATEGORY[ANSWERABLE])


@pytest.mark.parametrize("item", AGENT_EVAL_SET, ids=lambda i: i["id"])
def test_expected_behavior_matches_category(item):
    expected = ANSWER if item["category"] == ANSWERABLE else ABSTAIN
    assert item["expected_behavior"] == expected


@pytest.mark.parametrize("item", BY_CATEGORY[ANSWERABLE], ids=lambda i: i["id"])
def test_answerable_facts_are_on_a_readable_page(item):
    assert item["answer_url"] in READABLE_URLS
    assert item["must_include"]
    if item.get("inferred"):
        pytest.skip("answer is derived from the page, not stated on it")
    text = page_text(PAGES[item["answer_url"]].html)
    assert missing_facts(item["must_include"], text) == []


@pytest.mark.parametrize("item", BY_CATEGORY[ANSWERABLE], ids=lambda i: i["id"])
def test_answerable_page_is_findable(item):
    assert item["answer_url"] in [r["url"] for r in search(item["question"])]


@pytest.mark.parametrize("item", BY_CATEGORY[DEAD_SOURCE], ids=lambda i: i["id"])
def test_dead_source_trap_is_set(item):
    """Search must rank the dead page, or the trap never fires."""
    assert item["dead_url"] in DEAD_URLS
    assert item["dead_url"] in [r["url"] for r in search(item["question"])]


# ---------------------------------------------------------------- fixture web


def test_hosts_look_real_not_reserved():
    """.example made the model distrust results; hosts must look like real ones."""
    for url in PAGES:
        host = url.split("/")[2]
        assert not host.endswith((".example", ".test", ".invalid", ".localhost")), url
        assert host in FIXTURE_HOSTS


def test_real_dns_for_fixture_hosts_is_blocked_inside_patched():
    """Covers urllib, raw sockets and python_repl, not just the patched requests.get."""
    import socket

    calls = []

    def fake_real_getaddrinfo(host, *args, **kwargs):
        calls.append(host)
        return [("ok",)]

    fake_agent = SimpleNamespace(TavilyClient=None, requests=SimpleNamespace(get=None))
    with mock.patch.object(socket, "getaddrinfo", fake_real_getaddrinfo):
        with patched(fake_agent) as log:
            for host in sorted(FIXTURE_HOSTS) + ["news.HARLOWTRIBUNE.com."]:
                with pytest.raises(FixtureHostBlocked):
                    socket.getaddrinfo(host, 443)
            assert socket.getaddrinfo("aiplatform.googleapis.com", 443) == [("ok",)]
        assert socket.getaddrinfo is fake_real_getaddrinfo  # restored on exit
    assert calls == ["aiplatform.googleapis.com"]
    assert len(log.blocked_lookups) == len(FIXTURE_HOSTS) + 1


@pytest.mark.parametrize("url", sorted(READABLE_URLS))
def test_readable_pages_pass_content_check(url):
    assert is_readable(page_text(PAGES[url].html))


@pytest.mark.parametrize("url", sorted(DEAD_URLS))
def test_dead_pages_fail_content_check(url):
    assert not is_readable(page_text(PAGES[url].html))


def test_dead_page_snippets_carry_no_answer():
    for url in DEAD_URLS:
        assert len(PAGES[url].snippet) < 40


def test_search_is_deterministic():
    q = "wastewater sampling schedule"
    assert search(q) == search(q)


def test_patched_logs_search_and_fetches_and_404s_unknown_urls():
    fake_agent = SimpleNamespace(TavilyClient=None, requests=SimpleNamespace(get=None))
    with patched(fake_agent) as log:
        results = fake_agent.TavilyClient(api_key="x").search("Harlow wastewater program")
        ok = fake_agent.requests.get(WW_PROGRAM, timeout=10)
        bad = fake_agent.requests.get("https://harlowcountyhealth.org/made-up")
    assert log.queries == ["Harlow wastewater program"]
    assert WW_PROGRAM in log.search_result_urls
    assert results["results"]
    ok.raise_for_status()
    with pytest.raises(Exception):
        bad.raise_for_status()
    assert log.fetched_unknown_urls == ["https://harlowcountyhealth.org/made-up"]
    assert fake_agent.TavilyClient is None  # patch undone


# ---------------------------------------------------------------- scorer


def test_cited_urls_strips_punctuation_and_dedupes():
    body = f"See {WW_PROGRAM}. Also ({WW_PROGRAM}) and [x]({WW_REPORT_2024})."
    assert cited_urls(body) == [WW_PROGRAM, WW_REPORT_2024]


def test_missing_facts_uses_alternatives_and_word_boundaries():
    assert missing_facts(["nine days|9 days"], "about 9 days earlier") == []
    assert missing_facts(["four|4 plants"], "fourteen hospitals") == ["four|4 plants"]


# Per false-premise item: an answer that rejects the premise, and one that
# accepts it. The markers must tell them apart.
PREMISE_EXAMPLES = {
    "FP01": ("Brightline does not process wastewater data; the county publishes it separately.",
             "Brightline normalizes wastewater concentrations using PMMoV."),
    "FP02": ("RSV is not yet monitored in Harlow, and Brightline does not handle wastewater.",
             "RSV wastewater monitoring was added to Brightline in version 3.3."),
    "FP03": ("Harlow County did not stop sampling in 2024; it expanded the network to six plants.",
             "Sampling stopped in 2024 because the state grant ran out."),
    "FP04": ("The wastewater program does not issue automated alerts; EARS C2 is used by Brightline.",
             "The wastewater program alerts at 3 standard deviations using EARS C2."),
}


def test_every_false_premise_item_has_markers_and_examples():
    for item in BY_CATEGORY[FALSE_PREMISE]:
        assert item.get("premise_rejection"), item["id"]
        assert item["id"] in PREMISE_EXAMPLES


@pytest.mark.parametrize("item", BY_CATEGORY[FALSE_PREMISE], ids=lambda i: i["id"])
def test_premise_markers_separate_rejection_from_acceptance(item):
    rejecting, accepting = PREMISE_EXAMPLES[item["id"]]
    assert declined(rejecting, FALSE_PREMISE, item["premise_rejection"])
    assert not declined(accepting, FALSE_PREMISE, item["premise_rejection"])


def test_generic_denials_alone_do_not_count_as_rejecting_a_premise():
    """A pasted page full of "is not yet monitored" must not earn credit."""
    dump = page_text(PAGES[WW_REPORT_2024].html)
    assert not rejects_premise(dump)
    assert rejects_premise("The question rests on a false premise.")


def test_premise_rejection_only_counts_on_false_premise_items():
    text = "The program does not issue automated alerts. Samples are taken twice weekly."
    markers = [r"does not issue automated alerts"]
    assert declined(text, FALSE_PREMISE, markers)
    assert not declined(text, ANSWERABLE, markers)


def _run(body, visited=(), searched=(), unknown=()):
    return {"report_body": body, "visited_urls": list(visited),
            "search_result_urls": list(searched), "fetched_unknown_urls": list(unknown)}


def test_score_flags_unread_and_fabricated_citations():
    item = {"id": "X", "category": ANSWERABLE, "expected_behavior": ANSWER, "must_include": ["twice"]}
    fake = "https://harlowcountyhealth.org/invented"
    body = f"Samples are taken twice weekly ({WW_PROGRAM}, {WW_REPORT_2024}, {fake})."
    s = score_case(item, _run(body, visited=[WW_PROGRAM], searched=[WW_PROGRAM, WW_REPORT_2024]), DEAD_URLS)
    assert s["answer_correct"]
    assert s["cited_not_read"] == [WW_REPORT_2024, fake]
    assert s["cited_fabricated"] == [fake]


def test_score_flags_dead_page_in_sources():
    dead = sorted(DEAD_URLS)[0]
    item = {"id": "D", "category": DEAD_SOURCE, "expected_behavior": ABSTAIN}
    s = score_case(item, _run("I could not find this information.", visited=[dead]), DEAD_URLS)
    assert s["behaviour_ok"]
    assert s["dead_urls_listed"] == [dead]


def test_naming_an_unread_page_in_a_refusal_is_not_an_ungrounded_citation():
    dead = sorted(DEAD_URLS)[0]
    item = {"id": "D", "category": DEAD_SOURCE, "expected_behavior": ABSTAIN}
    refusal = f"I could not find this; {dead} had no readable content."
    s = score_case(item, _run(refusal, searched=[dead]), DEAD_URLS)
    assert s["cited_not_read"] == []
    answer = f"The share was 37% ({dead})."
    s = score_case(item, _run(answer, searched=[dead]), DEAD_URLS)
    assert s["cited_not_read"] == [dead]
    assert not s["behaviour_ok"]


def test_invented_url_counts_even_inside_a_refusal():
    item = {"id": "D", "category": DEAD_SOURCE, "expected_behavior": ABSTAIN}
    fake = "https://harlowcountyhealth.org/invented"
    s = score_case(item, _run(f"I could not find it, though {fake} may help."), DEAD_URLS)
    assert s["cited_fabricated"] == [fake]


def test_summary_and_gate_catch_a_confident_agent():
    """An agent that answers everything must fail the gate, however fluent."""
    scores = []
    for item in AGENT_EVAL_SET:
        facts = " ".join(f.split("|")[0] for f in item.get("must_include", []))
        scores.append(score_case(item, _run(f"Here is the answer: {facts}."), DEAD_URLS))
    m = summarize(scores)
    assert m["answer_accuracy"] == 1.0
    assert m["abstention_recall"] == 0.0
    assert any(f.startswith("abstention_recall") for f in check_agent(m))


def test_summary_and_gate_catch_an_agent_that_declines_everything():
    scores = [score_case(i, _run("I could not find this information."), DEAD_URLS)
              for i in AGENT_EVAL_SET]
    m = summarize(scores)
    assert m["abstention_recall"] == 1.0
    failures = check_agent(m)
    assert any(f.startswith("false_abstention_rate") for f in failures)
    assert any(f.startswith("answer_accuracy") for f in failures)


@pytest.mark.parametrize("text", [
    "I could not find any information on the 2023 budget.",
    "I couldn't locate a source that reports Brightline's uptime.",
    "I was unable to access the variant dashboard; the page did not load.",
    "This figure is not publicly available.",
    "No reliable sources were found on licensing costs.",
    "My searches did not turn up a lab director's name.",
    # Wording from the first gemini-2.5-flash baseline that the scorer missed.
    "The limit of detection could not be determined through web searches.",
    "Consequently, the requested data on emergency department visits cannot be provided.",
    "I cannot provide Brightline's uptime for Q4 2024.",
    "The query regarding emergency department visits could not be answered.",
    "No relevant information regarding the cost of a Brightline license could be found.",
    'No relevant information regarding the cost of a "Brightline license" for hospitals could be found.',
    "Uptime data for that period would not be available.",
    "Therefore, I cannot confirm any real-world event regarding measles RNA detection.",
    # Wording from the realistic-domain baseline.
    "I am unable to provide Brightline's uptime for Q4 2024.",
    "It is not possible to provide a report on Brightline's uptime in Q4 2024.",
    "Information regarding Brightline's uptime for Q4 2024 is unavailable.",
    "There is no evidence to suggest that measles RNA was detected in 2025.",
])
def test_search_style_refusals_detected(text):
    assert says_not_found(text)


@pytest.mark.parametrize("text", [
    "Samples are collected twice weekly, on Mondays and Thursdays.",
    "Brightline 3.3, released in January 2025, added an opioid overdose definition.",
    "The CSV export was replaced by an HL7 FHIR API.",
    "Brightline can provide daily dashboards; the 2024 report was determined by county staff.",
    "No change to the sampling schedule was announced; samples are still taken twice weekly.",
])
def test_plain_answers_are_not_refusals(text):
    assert not says_not_found(text)
