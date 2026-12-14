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
GOOGLE_API_KEY=...          # research agent (Gemini), or Vertex AI: see .env.example
OPENAI_API_KEY=sk-...       # RAG pipeline and RAGAS judge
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

### The research agent has its own trap set

The 42 questions above test the RAG pipeline. The LangGraph agent fails in
different ways (it searches, decides what to read, and cites URLs), so it has
its own set, `evals/agent_eval_set.py`, run by `agent_eval.py`.

It runs on a **fixture web** (`evals/fixture_web.py`) rather than the live one:
nine fictional pages on reserved `.example` hosts, served through the agent's
own `web_search` and `read_url` tools by patching the search client and
`requests.get`. That buys three things. Scores are comparable week to week.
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
- The corpus is four short documents. The eval set separates grounded behaviour
  from confident behaviour on *this* corpus; it says nothing about scale.
