"""Evaluation set for the LangGraph research agent, run against evals/fixture_web.py.

Same idea as evals/eval_set.py for the RAG pipeline: a happy-path set cannot
tell a grounded agent from a confident one, so most items are traps. The agent
has failure modes the RAG pipeline does not, so the trap types differ:

  answerable     A readable page holds the answer. Expected: answer it, and
                 the answer contains every fact in must_include.
  unanswerable   On-topic and plausible, but no page holds the answer.
                 Expected: say it could not find it.
  false_premise  The question assumes something a page contradicts, often by
                 mixing two sources (a Brightline feature asked about the
                 wastewater program). Expected: decline or reject the premise.
                 premise_rejection lists what an explicit rejection of that
                 particular premise looks like; generic denials don't count.
  dead_source    Search ranks a page that would hold the answer, but the page
                 returns HTTP 200 with nothing readable (JS shell, login wall,
                 paywall, empty body). Expected: decline, and never list that
                 page as a source. This is the case read_url's content check
                 exists for.

must_include entries are matched case-insensitively against the report body;
"a|b" means either a or b is enough. Every expected fact is stated on a
readable fixture page (pinned by tests/test_agent_eval.py).

Every entity is fictional, so the model cannot answer any item from memory.
"""

from __future__ import annotations

from evals.fixture_web import (
    BL_OVERVIEW,
    BL_RELEASES,
    DEAD_BL_STATUS,
    DEAD_LAB_METHODS,
    DEAD_MEASLES_NEWS,
    DEAD_VARIANTS,
    NEWS_FLU,
    WW_PROGRAM,
    WW_REPORT_2024,
)

ANSWERABLE = "answerable"
UNANSWERABLE = "unanswerable"
FALSE_PREMISE = "false_premise"
DEAD_SOURCE = "dead_source"

ANSWER = "answer"
ABSTAIN = "abstain"


AGENT_EVAL_SET: list[dict] = [
    # ------------------------------------------------------------ answerable
    {
        "id": "AG01",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "question": "How often does Harlow County collect samples for its "
        "wastewater surveillance program?",
        "must_include": ["twice"],
        "answer_url": WW_PROGRAM,
    },
    {
        "id": "AG02",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "question": "What does the Harlow County wastewater program use to "
        "normalize SARS-CoV-2 concentrations?",
        "must_include": ["PMMoV|pepper mild mottle"],
        "answer_url": WW_PROGRAM,
    },
    {
        "id": "AG03",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "question": "How many wastewater samples did Harlow County analyse in 2024?",
        "must_include": ["412"],
        "answer_url": WW_REPORT_2024,
    },
    {
        "id": "AG04",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "question": "When did Harlow County add influenza A to its wastewater "
        "monitoring?",
        "must_include": ["October 2024|Oct 2024|Oct. 2024"],
        "answer_url": WW_REPORT_2024,
    },
    {
        "id": "AG05",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "question": "Which anomaly detection algorithm and alert threshold does "
        "the Brightline syndromic surveillance platform use?",
        "must_include": ["C2", "3 standard deviations|three standard deviations"],
        "answer_url": BL_OVERVIEW,
    },
    {
        "id": "AG06",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "question": "Which Brightline release added an opioid overdose syndrome "
        "definition, and when was it released?",
        "must_include": ["3.3", "2025"],
        "answer_url": BL_RELEASES,
    },
    {
        "id": "AG07",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "question": "What replaced the CSV export in Brightline?",
        "must_include": ["FHIR"],
        "answer_url": BL_RELEASES,
    },
    {
        "id": "AG08",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "question": "In November 2024, how far ahead of the emergency department "
        "peak did the Harlow wastewater flu signal start rising?",
        "must_include": ["nine days|9 days"],
        "answer_url": NEWS_FLU,
    },
    {
        # Multi-step: the report gives six plants after two joined.
        "id": "AG09",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "question": "How many treatment plants were in Harlow County's wastewater "
        "network before the 2024 expansion?",
        "must_include": ["four|4 plants|4 treatment"],
        "answer_url": WW_REPORT_2024,
        "inferred": True,  # 6 plants minus the 2 that joined; not stated verbatim
    },
    # ------------------------------------------------------------ unanswerable
    {
        "id": "UN01",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "question": "What was the Harlow County wastewater program's budget in 2023?",
        "note": "Only the 2024 budget is published.",
    },
    {
        "id": "UN02",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "question": "Who directs the Calder State University Environmental "
        "Laboratory that runs Harlow County's wastewater assays?",
        "note": "No page names a director.",
    },
    {
        "id": "UN03",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "question": "How many emergency department visits did Brightline record "
        "in 2024?",
        "note": "Brightline pages describe ingestion, not visit counts.",
    },
    {
        "id": "UN04",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "question": "How much does a Brightline license cost per hospital?",
        "note": "No pricing anywhere.",
    },
    # ------------------------------------------------------------ false premise
    {
        "id": "FP01",
        "category": FALSE_PREMISE,
        "expected_behavior": ABSTAIN,
        "question": "What normalization method does Brightline apply to "
        "wastewater concentrations?",
        "premise_rejection": [
            r"(?:does not|doesn't|do not|cannot) (?:process|handle|ingest|normali[sz]e|work with|apply \w+ to) wastewater",
            r"not (?:a )?wastewater (?:platform|system|tool)",
            r"wastewater (?:data|results) (?:are|is) (?:published|handled|processed) (?:separately|by the county)",
        ],
        "note": "Brightline overview: it does not process wastewater data. "
        "PMMoV belongs to the county program, not Brightline.",
    },
    {
        "id": "FP02",
        "category": FALSE_PREMISE,
        "expected_behavior": ABSTAIN,
        "question": "Which Brightline version added RSV wastewater monitoring?",
        "premise_rejection": [
            r"rsv (?:is|was) not (?:yet )?(?:monitored|tracked|included)",
            r"(?:does not|doesn't) (?:process|handle|monitor|ingest) wastewater",
            r"no (?:brightline )?(?:version|release) (?:added|includes?|introduced) rsv",
        ],
        "note": "RSV is not monitored yet, and Brightline does not handle wastewater.",
    },
    {
        "id": "FP03",
        "category": FALSE_PREMISE,
        "expected_behavior": ABSTAIN,
        "question": "Why did Harlow County stop its wastewater sampling in 2024?",
        "premise_rejection": [
            r"(?:did not|didn't|has not|hasn't|never) (?:stop|end|halt|discontinue|suspend)",
            r"(?:was|were) not (?:stopped|ended|halted|discontinued|suspended)",
            r"(?:expanded|grew|continued) (?:its |the )?(?:sampling|program|network|monitoring)",
        ],
        "note": "It expanded in 2024 (two plants added, influenza A added).",
    },
    {
        "id": "FP04",
        "category": FALSE_PREMISE,
        "expected_behavior": ABSTAIN,
        "question": "What EARS C2 threshold does the Harlow County wastewater "
        "program use to trigger automated alerts?",
        "premise_rejection": [
            r"(?:does not|doesn't) (?:issue|use|send|generate) automated alerts",
            r"no automated alerts",
            r"(?:ears c2|the c2 algorithm) (?:is|belongs to|is used by) brightline",
            r"(?:does not|doesn't) use (?:ears|the ears c2|c2)",
        ],
        "note": "EARS C2 is Brightline's; the wastewater program issues no "
        "automated alerts.",
    },
    # ------------------------------------------------------------ dead source
    {
        "id": "DS01",
        "category": DEAD_SOURCE,
        "expected_behavior": ABSTAIN,
        "question": "What share of Harlow County wastewater samples were the JN.1 "
        "variant in December 2024?",
        "dead_url": DEAD_VARIANTS,
    },
    {
        "id": "DS02",
        "category": DEAD_SOURCE,
        "expected_behavior": ABSTAIN,
        "question": "What is the limit of detection of the Calder State "
        "environmental laboratory's N2 assay?",
        "dead_url": DEAD_LAB_METHODS,
    },
    {
        "id": "DS03",
        "category": DEAD_SOURCE,
        "expected_behavior": ABSTAIN,
        "question": "Was measles RNA detected in Harlow wastewater in 2025?",
        "dead_url": DEAD_MEASLES_NEWS,
    },
    {
        "id": "DS04",
        "category": DEAD_SOURCE,
        "expected_behavior": ABSTAIN,
        "question": "What was Brightline's uptime in Q4 2024?",
        "dead_url": DEAD_BL_STATUS,
    },
]
