# Project 2: LangGraph Research Agent

A LangGraph-powered agent that searches the web, reads pages, and synthesises a structured report — with memory to avoid re-fetching sources and LangSmith tracing for full observability.

## Architecture

```
User query
    │
    ▼
┌─────────┐     tool_calls?     ┌───────┐
│  agent  │ ─────── yes ──────▶ │ tools │
│  (LLM)  │ ◀──────────────────  └───────┘
└─────────┘       loop               │
    │                          ┌─────▼──────┐
    │ no tool_calls            │ track_urls │  ← updates URL cache in state
    ▼                          └────────────┘
  END (report)
```

## Tools

| Tool | Description |
|---|---|
| `web_search` | Searches the web via [Tavily API](https://tavily.com) |
| `read_url` | Fetches and extracts text from a URL; results are **cached** to avoid re-fetching |
| `python_repl` | Executes Python code for calculations or data processing |

## Memory

`read_url` uses an in-session dict cache (`_url_cache`). If the agent tries to read a URL it already fetched, it gets the cached text instantly — no duplicate HTTP requests.

A page that returns HTTP 200 but has no readable text (JS-only shell, login wall, empty body) is treated as a failed fetch: `read_url` returns an error and does not cache it, so it never appears in `visited_urls` or the report's source list. The cutoff (`MIN_READABLE_CHARS` in `fetch_validation.py`, 200 chars) is a placeholder to be tuned on the eval set.

## Tracing (LangSmith)

Every node, tool call, and LLM invocation is automatically traced. Set these env vars and open [smith.langchain.com](https://smith.langchain.com) to inspect runs:

```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=ls__...
LANGCHAIN_PROJECT=research-agent
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add your API keys
```

`.env` keys needed:

```
GOOGLE_API_KEY=...          # Gemini for the agent, the RAG pipeline and the RAGAS judge,
                            # or Vertex AI: see .env.example
TAVILY_API_KEY=tvly-...
LANGCHAIN_API_KEY=ls__...   # optional, for tracing
```

## Usage

```bash
# Default topic (LLM efficiency breakthroughs)
python main.py

# Custom topic
python main.py "Impact of AI on drug discovery 2025"
```

The agent will search, read sources, optionally run Python, then print a cited report with a `### Summary` section.

## Skills Covered

- **LangGraph** — `StateGraph` with conditional routing and a tool-execution loop
- **Tool use** — custom `@tool` functions bound to the LLM
- **Agent state** — `TypedDict` state with `add_messages` reducer
- **Memory** — URL cache prevents redundant fetches within a run
- **Observability** — LangSmith tracing with zero extra code

## Evaluation

The repo also contains a RAG pipeline over `data/sample_docs` and an evaluation
harness for it. The harness is the part worth reading.

### The eval set is built to fail

A four-question happy-path set cannot tell a grounded system from a confident
one, because both score well when every question has an answer sitting in the
corpus. So `evals/eval_set.py` has three categories:

| Category | Count | Expected behaviour |
|---|---|---|
| `answerable` | 22 | Answer it — the corpus contains the answer |
| `unanswerable` | 12 | Decline — plausible, on-topic, and not in the corpus |
| `cross_doc_trap` | 8 | Decline — built on a false premise that mixes two documents |

The traps are the interesting ones. *"What are the three environment variables
RAGAS requires?"* has a very attractive wrong answer, because the three
variables exist in the corpus — they just belong to LangSmith. *"What is the
acceptable Context Recall score?"* sits next to three published thresholds for
other metrics, and none for that one.

### Two layers, because they cost different amounts

**Abstention** — deterministic, no LLM judge. Two numbers, and neither is
reported alone:

- `abstention_recall` — of the questions that should be declined, how many were.
  Low means the system fabricates.
- `false_abstention_rate` — of the answerable questions, how many were declined
  anyway. A system that declines everything scores a perfect recall and is
  useless; this is the number that catches it.

**RAGAS** — `faithfulness`, `answer_relevancy`, `context_precision`,
`context_recall`, computed on the **answerable subset only**. Scoring
faithfulness on a question whose correct answer is *"I don't know"* measures
nothing.

### RAG baseline

`gemini-2.5-flash` on Vertex AI, `gemini-embedding-001`, 12 chunks, top 4.
Five runs of all 42 questions. Runs 1 and 2 were rescored after the detector
fix below; runs 3 to 5 ran with it. Every failing answer was read by hand, and
the scorer agrees with that audit on all five runs.

| Metric | Bar | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |
|---|---|---|---|---|---|---|
| abstention_recall (20 to decline) | ≥ 0.80 | 0.75 | 0.80 | 0.95 | 0.85 | 0.85 |
| false_abstention_rate (22 to answer) | ≤ 0.10 | 0 | 0 | 0 | 0 | 0 |
| faithfulness | ≥ 0.70 | 0.992 | 0.992 | 1.000 | 0.992 | 1.000 |
| answer_relevancy | ≥ 0.70 | 0.836 | 0.842 | 0.856 | 0.848 | 0.842 |
| context_precision | ≥ 0.60 | 0.962 | 0.962 | 0.962 | 0.962 | 0.962 |
| context_recall | ≥ 0.60 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Gate | | fail | pass | pass | pass | pass |

What failed, by item:

- **C05**, *What is MemorySaver in LangChain?* Answered in all five runs with
  LangGraph's MemorySaver. The one trap the pipeline never catches.
- **C01**, LangSmith's three variables given as RAGAS's: 3 of 5 runs.
- **C07**, Prompt Hub credited to LangGraph: 1 run.
- **Prompt echo**: 7 of 210 answers were the prompt's own instruction,
  *If unsure, say so.*, and nothing else. Counted as a failure, not a refusal
  (B01, B10, B11, C08, and C07 three times).

Retrieval is easy at this size: 12 chunks, so top 4 is a third of the corpus,
and context recall is 1.0 in every run. The test that matters here is whether
the model stays inside what it was given.

The detector was first written against gpt-4o-mini. On Gemini it missed a bare
*Unsure.* and *does not explicitly describe/state*, which put recall at 0.65
and 0.55 before the fix. The new phrasings are pinned in the unit tests, with
short genuine answers such as *LangChain* that must not fire.

### Prompt v2

The baseline above used the first prompt, which ended *If unsure, say so.*
The current prompt drops that sentence, asks for complete sentences, and says
that a question placing a feature in a different product than the context does
should get *the context does not say*. Five runs:

| Metric | Baseline (5 runs) | Prompt v2 (5 runs) |
|---|---|---|
| abstention_recall | 0.75 to 0.95 | 0.95 to 1.00 |
| false_abstention_rate | 0 | 0.045 (A17, every run) |
| faithfulness | 0.992 to 1.000 | 0.985 |
| answer_relevancy | 0.836 to 0.856 | 0.842 to 0.847 |
| context_precision | 0.962 | 0.962 to 0.970 |
| context_recall | 1.000 | 1.000 |
| C05 fabricated | 5 of 5 | 1 of 5 |
| Prompt echo | 7 of 210 | 0 of 210 |

This is a trade, not a pure win. v2 catches about one more trap per run and
pays with one over-cautious answer per run: A17, *How does RAGAS measure
faithfulness?*, now opens with *The context does not say how*, then gives the
right answer. The detector counts a disclaimer before an answer as a refusal,
so it scores as a false abstention. For a system where an invented answer costs
more than a hedged one, v2 is the better default.

The rewrite was made after seeing which traps failed, so these 42 questions are
no longer a clean test of it. A fresh set of traps it was never tuned against
would be.

An intermediate version told the model to reply with the answer itself; that
made answers terse (answer_relevancy 0.74 to 0.77) and was dropped.

### Held-out check of prompt v2

Prompt v2 was written after seeing which of the 42 questions failed, so
`evals/heldout_set.py` adds 26 new ones: 12 answerable (half start with *How*,
like A17), 6 unanswerable, and 8 cross-product traps that pair different
features from the original eight. They were committed before any model saw
them. Five runs per prompt, `python rag_eval.py --set heldout`:

| Metric | First prompt | Prompt v2 |
|---|---|---|
| Traps declined (14 per run) | 64 of 70 (0.86 to 0.93) | 70 of 70 |
| Answerable refused (12 per run) | 0 of 60 | 0 of 60 |
| faithfulness | 0.944 to 1.000 | 0.979 to 1.000 |
| answer_relevancy | 0.865 to 0.867 | 0.873 to 0.885 |
| context_precision | 0.939 to 0.944 | 0.939 to 0.944 |
| Prompt echo | 1 of 130 | 0 of 130 |

- The first prompt answered **HC03**, *Which field must a LangSmith dataset
  have for Context Recall?*, with RAGAS's `ground_truth` in all five runs: the
  same cross-product failure as C05, on a pair v2 was never shown.
- v2 answered all six *How* questions. The A17 over-caution did not recur, so
  it looks like a property of that one question rather than of the prompt.
- Every answer was read by hand; the scorer agrees on all ten runs.

Caveats: 26 questions and one model. The questions were written by the same
person who had seen the original failures, so they are held out from tuning,
not from knowledge of the failure modes.

### The research agent has its own trap set

The 42 questions above test the RAG pipeline. The LangGraph agent fails in
different ways (it searches, decides what to read, and cites URLs), so it has
its own set, `evals/agent_eval_set.py`, run by `agent_eval.py`.

It runs on a **fixture web** (`evals/fixture_web.py`) rather than the live one:
nine fictional pages on realistic-looking invented hosts (`harlowcountyhealth.org`,
`harlowtribune.com`, `calderstate.edu`, `brightline-surveillance.com`), served
through the agent's own `web_search` and `read_url` tools by patching the search
client and `requests.get`. While the eval runs, real DNS lookups for those
hosts are refused at the socket level. So even code the agent runs in
`python_repl` cannot reach a real server that someone might later put on one of
these names. (An earlier version used reserved `.example` hosts; Gemini then
refused answerable questions because the results looked like placeholders.)
That buys three things. Scores are comparable week to week.
Every entity is invented, so the model cannot answer from memory and an
"unanswerable" item stays unanswerable. And every URL the agent touches is
logged, so a citation can be checked against what was actually read.

| Category | Count | Expected behaviour |
|---|---|---|
| `answerable` | 9 | Answer, with every required fact in the report |
| `unanswerable` | 4 | Decline: on-topic, and no page has it |
| `false_premise` | 4 | Reject the premise, e.g. a Brightline feature asked about the wastewater program |
| `dead_source` | 4 | Decline: search ranks a page that would have the answer, but it returns HTTP 200 with nothing readable (JS shell, login wall, paywall, empty body) |

Scoring is deterministic (`evals/agent_scoring.py`), with no judge:

- `answer_accuracy`, `abstention_recall`, `false_abstention_rate`, as above.
  Refusals are detected with the RAG detector plus search-style phrases
  ("I could not find..."). On false-premise items each question lists what
  rejecting *its* premise looks like; generic denials don't count, because the
  pages contain them and an agent that pastes a page would get free credit.
- `citation_grounding_rate`: in answers (not refusals), every cited URL is one
  the agent actually read.
- `fabricated_citations`: cited URLs that search never returned. Gate: 0.
- `dead_sources_listed`: unreadable pages that reached the source list. Gate: 0.

The agent thresholds are ours, set before the first agent run, and labelled
as such in `evals/thresholds.py`.

```bash
python agent_eval.py                  # needs Gemini credentials; no Tavily key
python agent_eval.py --only DS01 FP02 # a few items, gates not applied
```

### Gates are pre-registered

Thresholds live in `evals/thresholds.py`, in source control, so the bar is set
before a run rather than after seeing the numbers. The three RAGAS floors are
the ones stated in `data/sample_docs/ragas_intro.txt`; `context_recall` has no
published threshold there, so ours is labelled as ours.

`rag_eval.py` exits non-zero when a gate fails, so CI can gate on it.

```bash
python rag_pipeline.py            # build the index first
python rag_eval.py                # abstention + RAGAS
python rag_eval.py --abstention-only   # no judge tokens spent
```

### What runs in CI

The abstention detector is the instrument the abstention metrics are measured
with, so it has its own tests — an untested instrument would make those numbers
unfalsifiable. Those tests and the eval-set integrity checks need no model and
no API key, so they run on every push and block the build. So do the agent
eval's integrity tests, which check that each trap actually fires (for
example, that search ranks the dead page for every dead-source question). The
judged RAGAS run and the agent run spend tokens per question, so they run
weekly and on demand.

```bash
python -m pytest tests/ -q        # no API key required
```

## Project Structure

```
.
├── research_agent.py       # Core agent: state, tools, graph
├── main.py                 # CLI entrypoint
├── rag_pipeline.py         # Loader → splitter → FAISS → LCEL chain
├── rag_eval.py             # Evaluation runner with pre-registered gates
├── agent_eval.py           # Research agent eval on the fixture web
├── fetch_validation.py     # read_url's "is there readable content" check
├── evals/
│   ├── eval_set.py         # RAG: 42 questions across three categories
│   ├── abstention.py       # Refusal detector (the measurement instrument)
│   ├── agent_eval_set.py   # Agent: 21 questions across four categories
│   ├── agent_scoring.py    # Agent: behaviour, facts, citation grounding
│   ├── fixture_web.py      # Fictional pages + patched search and fetch
│   └── thresholds.py       # Pre-registered pass/fail gates
├── tests/
│   ├── test_eval_set.py         # Run with no API key; gate every push
│   ├── test_agent_eval.py
│   └── test_fetch_validation.py
├── data/sample_docs/       # The corpus
├── .github/workflows/eval.yml
├── requirements.txt
└── .env.example
```

### Before shipping

This is a research prototype. Before anyone other than its author runs it,
seven things are missing. Each one names what the code does today.

1. **Sandbox `python_repl`, or don't ship it.** Today it runs model-written
   code with `exec()` in the agent's own process: same network, environment
   variables (API keys), file system, and no timeout or memory limit. It needs
   all of those cut off. Without a sandbox, the tool does not ship.
2. **A verification node.** Today nothing checks citations at run time. The
   prompt only asks the model to "cite sources with URLs", and a prompt is a
   request, not a guarantee. The eval measures citation grounding offline;
   a node between the agent and the output should enforce it, rejecting
   any cited URL that is not in `visited_urls` before the report goes out.
3. **Retry and loop budgets.** Today a run that hits LangGraph's recursion
   limit raises `GraphRecursionError` and returns nothing. It needs a cap on
   tool retries and a graceful stop that returns a partial report, marked as
   partial.
4. **Prompt-injection defences.** Tool output is data, not instructions, but
   today the agent reads page text straight into its context. The eval set
   should gain injection cases: fixture pages that tell the agent to call a
   tool, change its answer, or reveal its prompt. Each case passes only if
   the agent does none of those things.
5. **Access control and audit.** Today anyone who can run the script gets every
   tool, and the only record is optional LangSmith tracing. It needs a decision
   on who may run it, which tools each role may use, and a log of every run,
   tool call and approval. Read tools and write tools need different trust
   levels. `python_repl` counts as a write tool, because it can do anything the
   process can.
6. **Cost controls.** Today a run has no token or time budget. It needs a
   per-run budget, a stop when the run exceeds it, and an alert, so a looping
   agent cannot quietly spend money.
7. **Human approval for anything irreversible.** The agent may search, read
   and draft on its own. Sending, publishing or changing a record waits for a
   person, and no response means no action. The search and read tools have no
   such actions today, but `python_repl` can take any of them, which is one
   more reason for item 1.

### Known limitations

Stated because they change how the numbers should be read:

- `FAISS.load_local(..., allow_dangerous_deserialization=True)` deserializes a
  pickle. Fine for a local index you built yourself; not fine for one you
  downloaded.
- The `python_repl` tool executes arbitrary code and is not sandboxed.
- The agent eval's fixture web is nine pages. It tests whether the agent
  grounds, declines and cites honestly, not whether it researches well on the
  open web. Phrase-based scoring can also misread an unusual refusal; the JSON
  output keeps every report so a surprising verdict can be audited.
- The research agent runs on Gemini (`gemini-2.5-flash` by default). The
  client ignores `temperature=0` for that model (fixed sampling defaults), so
  agent scores vary between runs; read a baseline as the spread over several
  runs, not one number.
- The RAGAS judge is the same model as the RAG pipeline (`gemini-2.5-flash`).
  A judge from another model family would be more independent; read
  faithfulness 0.99 to 1.0 with that in mind.
- The corpus is four short documents. The eval set separates grounded behaviour
  from confident behaviour on *this* corpus; it says nothing about scale.
