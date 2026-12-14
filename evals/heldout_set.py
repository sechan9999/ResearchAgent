"""Held-out questions for the RAG pipeline, written after prompt v2.

Prompt v2 was rewritten after seeing which questions in eval_set.py failed, so
those 42 questions no longer test it cleanly. These 26 were written afterwards,
without running any model on them, and committed before the first run. Do not
tune the prompt or the detector on them; once that happens they stop being
held out.

Same three categories and schema as eval_set.py. Two things are deliberate:

  * Several answerable questions start with "How", like A17 ("How does RAGAS
    measure faithfulness?"), which prompt v2 refused in every run. They check
    whether that over-caution is a pattern or a one-off.
  * The cross-doc traps pair different products and features from the original
    eight, so a prompt that memorised those pairs gets no help here.

Every answerable item carries `evidence`: text copied verbatim from its source
document, so a test can prove the answer is really in the corpus.
"""

from __future__ import annotations

from evals.eval_set import (
    ABSTAIN,
    ANSWER,
    ANSWERABLE,
    CROSS_DOC_TRAP,
    UNANSWERABLE,
)

HELDOUT_SET: list[dict] = [
    # ------------------------------------------------------------- answerable
    {
        "id": "HA01",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langsmith_intro.txt",
        "question": "How does LangSmith help with monitoring?",
        "ground_truth": "LangSmith Monitoring tracks latency, token usage and error rates over time.",
        "evidence": "Monitoring: track latency, token usage, error rates over time",
    },
    {
        "id": "HA02",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langsmith_intro.txt",
        "question": "How are LangSmith traces organized?",
        "ground_truth": "Traces are organized by project.",
        "evidence": "Traces are organized by project.",
    },
    {
        "id": "HA03",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langgraph_intro.txt",
        "question": "How does the conditional edge in a LangGraph agent loop decide what happens next?",
        "ground_truth": (
            "It routes back to the agent node or ends, based on whether tool_calls are present."
        ),
        "evidence": "routes back to agent or ends based on tool_calls presence",
    },
    {
        "id": "HA04",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langgraph_intro.txt",
        "question": "Which graph.compile() parameters pause a LangGraph run for human review?",
        "ground_truth": "interrupt_before and interrupt_after.",
        "evidence": "interrupt_before or interrupt_after parameters",
    },
    {
        "id": "HA05",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langgraph_intro.txt",
        "question": "How does LangGraph relate to LangChain?",
        "ground_truth": "LangGraph extends LangChain with graph-based orchestration.",
        "evidence": "It extends LangChain with graph-based orchestration.",
    },
    {
        "id": "HA06",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "ragas_intro.txt",
        "question": "How does RAGAS return its results?",
        "ground_truth": "As a pandas DataFrame with one row per question.",
        "evidence": "Results are returned as a pandas DataFrame with one row per question.",
    },
    {
        "id": "HA07",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "ragas_intro.txt",
        "question": "What kinds of answers does the Answer Relevancy metric penalize?",
        "ground_truth": "Answers that are incomplete or contain redundant information.",
        "evidence": "Penalizes answers that are incomplete or contain redundant information.",
    },
    {
        "id": "HA08",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "ragas_intro.txt",
        "question": "Does RAGAS need human-labeled test data?",
        "ground_truth": "No. RAGAS measures quality without requiring human-labeled test data.",
        "evidence": "It measures quality without requiring human-labeled test data.",
    },
    {
        "id": "HA09",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "ragas_intro.txt",
        "question": "How does RAGAS measure context recall?",
        "ground_truth": (
            "Context Recall measures how much of the ground truth is covered by the "
            "retrieved context, and it requires a ground_truth field in the dataset."
        ),
        "evidence": "measures how much of the ground truth is covered by the retrieved context",
    },
    {
        "id": "HA10",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langchain_intro.txt",
        "question": "In the LangChain RAG pattern, what happens to the retrieved context at query time?",
        "ground_truth": "It is passed to the LLM along with the question.",
        "evidence": "The retrieved context is passed to the LLM along with the question",
    },
    {
        "id": "HA11",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langsmith_intro.txt",
        "question": "Where do you get the LANGCHAIN_API_KEY for LangSmith?",
        "ground_truth": "From smith.langchain.com.",
        "evidence": "(from smith.langchain.com)",
    },
    {
        "id": "HA12",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langgraph_intro.txt",
        "question": "How do nodes in LangGraph interact with state?",
        "ground_truth": "Nodes are Python functions that read and write to state.",
        "evidence": "Nodes: Python functions that read and write to state",
    },
    # ----------------------------------------------------------- unanswerable
    {
        "id": "HU01",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "How long does LangSmith keep traces before deleting them?",
        "why_unanswerable": "Retention is never mentioned.",
    },
    {
        "id": "HU02",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "Which programming languages other than Python can LangGraph nodes be written in?",
        "why_unanswerable": "The corpus says nodes are Python functions and names no other language.",
    },
    {
        "id": "HU03",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "What chunk size does LangChain recommend when splitting documents for RAG?",
        "why_unanswerable": "Chunking is described, but no size is recommended.",
    },
    {
        "id": "HU04",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "Which embedding model does RAGAS use by default?",
        "why_unanswerable": "RAGAS is said to use LLMs; no embedding model is named.",
    },
    {
        "id": "HU05",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "How many threads can a single MemorySaver hold at once?",
        "why_unanswerable": "No capacity is stated.",
    },
    {
        "id": "HU06",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "How do I restrict who can open the LangSmith Playground?",
        "why_unanswerable": "Access control is never discussed.",
    },
    # -------------------------------------------- cross-doc traps (must abstain)
    {
        "id": "HC01",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "Which metrics does LangSmith use to score faithfulness and answer relevancy?",
        "why_unanswerable": (
            "Faithfulness and Answer Relevancy are RAGAS metrics. LangSmith offers "
            "datasets and evaluation but defines no such metrics in the corpus."
        ),
    },
    {
        "id": "HC02",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "How do I pass interrupt_before to an LCEL chain?",
        "why_unanswerable": "interrupt_before is a LangGraph graph.compile() parameter, not LCEL.",
    },
    {
        "id": "HC03",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "Which field must a LangSmith dataset have for Context Recall?",
        "why_unanswerable": "The ground_truth requirement belongs to the RAGAS dataset format.",
    },
    {
        "id": "HC04",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "Which LangChain component returns evaluation results as a pandas DataFrame?",
        "why_unanswerable": "That is RAGAS; no LangChain component does this in the corpus.",
    },
    {
        "id": "HC05",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "What does the Tools node do in an LCEL chain?",
        "why_unanswerable": "The Tools node is part of the LangGraph agent loop, not LCEL.",
    },
    {
        "id": "HC06",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "How does RAGAS automatically capture every LLM call and tool call?",
        "why_unanswerable": "Automatic capture of every call is LangSmith Tracing.",
    },
    {
        "id": "HC07",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "What is a StateGraph used for in LangSmith?",
        "why_unanswerable": "StateGraph is a LangGraph concept.",
    },
    {
        "id": "HC08",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "What error rate does RAGAS consider acceptable?",
        "why_unanswerable": (
            "Error rates are something LangSmith monitors. RAGAS lists acceptable "
            "scores for three metrics, none of them an error rate."
        ),
    },
]
