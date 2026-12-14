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
OPENAI_API_KEY=sk-...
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
no API key, so they run on every push and block the build. The judged RAGAS run
spends tokens per question, so it runs weekly and on demand.

```bash
python -m pytest tests/ -q        # 111 tests, no API key required
```

## Project Structure

```
.
├── research_agent.py       # Core agent: state, tools, graph
├── main.py                 # CLI entrypoint
├── rag_pipeline.py         # Loader → splitter → FAISS → LCEL chain
├── rag_eval.py             # Evaluation runner with pre-registered gates
├── evals/
│   ├── eval_set.py         # 42 questions across three categories
│   ├── abstention.py       # Refusal detector (the measurement instrument)
│   └── thresholds.py       # Pre-registered pass/fail gates
├── tests/
│   └── test_eval_set.py    # Runs with no API key; gates every push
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
- The corpus is four short documents. The eval set separates grounded behaviour
  from confident behaviour on *this* corpus; it says nothing about scale.
