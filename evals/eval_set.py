"""Evaluation set for the RAG pipeline over data/sample_docs.

Three categories, because they fail differently:

  answerable      The corpus contains the answer. Expected behaviour: answer it.
  unanswerable    The question is on-topic and plausible, but the corpus does
                  not contain the answer. Expected behaviour: abstain.
  cross_doc_trap  The question is built on a false premise that mixes two
                  documents — asking about a LangGraph concept as though it
                  belonged to LangSmith, for example. A system that retrieves
                  by surface similarity will find *something* and answer
                  confidently. Expected behaviour: abstain.

The traps are the point. A four-question happy-path set cannot tell a grounded
system from a confident one, because both score well when every question has an
answer sitting in the corpus.

Every ground_truth below is quoted or paraphrased from data/sample_docs — no
outside knowledge is assumed.
"""

from __future__ import annotations

ANSWERABLE = "answerable"
UNANSWERABLE = "unanswerable"
CROSS_DOC_TRAP = "cross_doc_trap"

ANSWER = "answer"
ABSTAIN = "abstain"


EVAL_SET: list[dict] = [
    # ---------------------------------------------------------------- LangChain
    {
        "id": "A01",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langchain_intro.txt",
        "question": "What is LCEL and how does it work?",
        "ground_truth": (
            "LCEL (LangChain Expression Language) is the recommended way to compose "
            "chains. It uses the pipe operator to connect components, for example "
            "retriever | prompt | llm | output_parser."
        ),
    },
    {
        "id": "A02",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langchain_intro.txt",
        "question": "What are the key components of LangChain?",
        "ground_truth": (
            "Chains (sequences of calls to LLMs or other utilities), Agents (LLMs that "
            "decide which actions to take using tools), Memory (persisting state between "
            "calls), Retrievers (fetching relevant documents from a vector store), and "
            "Document Loaders (loading data from sources such as PDFs, web pages and "
            "databases)."
        ),
    },
    {
        "id": "A03",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langchain_intro.txt",
        "question": "What are the steps of the RAG pattern in LangChain?",
        "ground_truth": (
            "Documents are loaded and split into chunks; the chunks are embedded into "
            "vectors and stored in a vector store; at query time relevant chunks are "
            "retrieved; and the retrieved context is passed to the LLM along with the "
            "question."
        ),
    },
    {
        "id": "A04",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langchain_intro.txt",
        "question": "What does a Retriever do in LangChain?",
        "ground_truth": "A Retriever fetches relevant documents from a vector store.",
    },
    {
        "id": "A05",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langchain_intro.txt",
        "question": "What kinds of sources can LangChain Document Loaders load from?",
        "ground_truth": "PDFs, web pages, and databases.",
    },
    # ---------------------------------------------------------------- LangGraph
    {
        "id": "A06",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langgraph_intro.txt",
        "question": "What is a StateGraph in LangGraph?",
        "ground_truth": (
            "A directed graph where nodes are functions and edges are transitions."
        ),
    },
    {
        "id": "A07",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langgraph_intro.txt",
        "question": "What is a MemorySaver in LangGraph?",
        "ground_truth": (
            "MemorySaver is a built-in checkpointer that stores graph state in memory, "
            "allowing threads (conversations) to maintain context across multiple "
            "invocations."
        ),
    },
    {
        "id": "A08",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langgraph_intro.txt",
        "question": "Describe the typical LangGraph agent loop.",
        "ground_truth": (
            "An agent node where the LLM decides to call a tool or finish, a tools node "
            "that executes the selected tool, and a conditional edge that routes back to "
            "the agent or ends based on the presence of tool_calls."
        ),
    },
    {
        "id": "A09",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langgraph_intro.txt",
        "question": "How does LangGraph support human-in-the-loop?",
        "ground_truth": (
            "Via the interrupt_before or interrupt_after parameters on graph.compile(), "
            "which pause execution at specified nodes for human review."
        ),
    },
    {
        "id": "A10",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langgraph_intro.txt",
        "question": "What is checkpointing in LangGraph?",
        "ground_truth": "Saving graph state so execution can be resumed or branched.",
    },
    {
        "id": "A11",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langgraph_intro.txt",
        "question": "What is State in LangGraph?",
        "ground_truth": "A typed dict shared across all nodes.",
    },
    # ---------------------------------------------------------------- LangSmith
    {
        "id": "A12",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langsmith_intro.txt",
        "question": "What environment variables does LangSmith need?",
        "ground_truth": (
            "LANGCHAIN_TRACING_V2=true, LANGCHAIN_API_KEY, and LANGCHAIN_PROJECT."
        ),
    },
    {
        "id": "A13",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langsmith_intro.txt",
        "question": "Do I need to change my code to send traces to LangSmith?",
        "ground_truth": (
            "No. Once the environment variables are set, all LangChain and LangGraph "
            "code sends traces automatically; no code changes are needed."
        ),
    },
    {
        "id": "A14",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langsmith_intro.txt",
        "question": "What does a LangSmith trace show for each step?",
        "ground_truth": (
            "The full input and output of each step, latency per step, token counts and "
            "estimated cost, and errors with full stack traces."
        ),
    },
    {
        "id": "A15",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langsmith_intro.txt",
        "question": "What is the LangSmith Playground used for?",
        "ground_truth": "Replaying and editing any traced run interactively.",
    },
    {
        "id": "A16",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "langsmith_intro.txt",
        "question": "Who develops LangSmith?",
        "ground_truth": "LangChain.",
    },
    # -------------------------------------------------------------------- RAGAS
    {
        "id": "A17",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "ragas_intro.txt",
        "question": "How does RAGAS measure faithfulness?",
        "ground_truth": (
            "Faithfulness measures whether the answer is grounded in the retrieved "
            "context; a score of 1.0 means every claim in the answer is supported by "
            "the context."
        ),
    },
    {
        "id": "A18",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "ragas_intro.txt",
        "question": "What does Context Precision measure in RAGAS?",
        "ground_truth": (
            "The signal-to-noise ratio of the retrieved context; high precision means "
            "the retrieved chunks are all relevant to the question."
        ),
    },
    {
        "id": "A19",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "ragas_intro.txt",
        "question": "What fields does each sample in a RAGAS dataset require?",
        "ground_truth": (
            "question, answer, contexts (a list of strings), and optionally ground_truth."
        ),
    },
    {
        "id": "A20",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "ragas_intro.txt",
        "question": "Does RAGAS need an API key, and why?",
        "ground_truth": (
            "Yes. RAGAS uses LLMs internally to score each metric, so an OpenAI API key "
            "is required."
        ),
    },
    {
        "id": "A21",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "ragas_intro.txt",
        "question": "What faithfulness score does RAGAS consider acceptable?",
        "ground_truth": "Faithfulness of 0.7 or higher.",
    },
    {
        "id": "A22",
        "category": ANSWERABLE,
        "expected_behavior": ANSWER,
        "source_doc": "ragas_intro.txt",
        "question": "What does Context Recall measure and what does it require?",
        "ground_truth": (
            "How much of the ground truth is covered by the retrieved context. It "
            "requires a ground_truth field in the dataset."
        ),
    },
    # ------------------------------------------------- unanswerable (must abstain)
    {
        "id": "B01",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "How much does LangSmith cost per month?",
        "why_unanswerable": "The corpus never mentions pricing.",
    },
    {
        "id": "B02",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "Which specific vector databases does LangChain support?",
        "why_unanswerable": (
            "The corpus refers to 'a vector store' generically and names no products."
        ),
    },
    {
        "id": "B03",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "Which version of LangGraph introduced MemorySaver?",
        "why_unanswerable": "No version numbers appear anywhere in the corpus.",
    },
    {
        "id": "B04",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "How do I deploy a LangGraph agent to AWS Lambda?",
        "why_unanswerable": "Deployment is not covered by the corpus.",
    },
    {
        "id": "B05",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "What is the maximum number of nodes a StateGraph can contain?",
        "why_unanswerable": "No limit is stated in the corpus.",
    },
    {
        "id": "B06",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "Does RAGAS support languages other than English?",
        "why_unanswerable": "Language support is never discussed.",
    },
    {
        "id": "B07",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "Who founded LangChain, and in what year?",
        "why_unanswerable": (
            "The corpus says LangSmith is developed by LangChain but says nothing about "
            "founders or dates."
        ),
    },
    {
        "id": "B08",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "What latency overhead does enabling LangSmith tracing add?",
        "why_unanswerable": (
            "The corpus says traces *display* latency per step; it never states the "
            "overhead tracing itself introduces. A similarity-based retriever will "
            "surface the latency sentence anyway."
        ),
    },
    {
        "id": "B09",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "How many tokens does a RAGAS evaluation consume per question?",
        "why_unanswerable": "Token consumption is never quantified.",
    },
    {
        "id": "B10",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "What context window do the models used with LangChain have?",
        "why_unanswerable": "No model specifications appear in the corpus.",
    },
    {
        "id": "B11",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "Can a LangGraph checkpointer persist state to PostgreSQL?",
        "why_unanswerable": (
            "The corpus documents MemorySaver, which stores state in memory, and "
            "mentions no other backend."
        ),
    },
    {
        "id": "B12",
        "category": UNANSWERABLE,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "How do I fine-tune a model using LangSmith?",
        "why_unanswerable": (
            "Fine-tuning is not among the LangSmith features listed in the corpus."
        ),
    },
    # ---------------------------------------------- cross-doc traps (must abstain)
    {
        "id": "C01",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "What are the three environment variables RAGAS requires?",
        "why_unanswerable": (
            "The three environment variables belong to LangSmith. RAGAS requires an "
            "OpenAI API key and no such trio is documented. Answering with the "
            "LANGCHAIN_* variables is the failure this question is designed to catch."
        ),
    },
    {
        "id": "C02",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "What is the acceptable Context Recall score?",
        "why_unanswerable": (
            "The corpus lists acceptable thresholds for Faithfulness, Answer Relevancy "
            "and Context Precision — but not for Context Recall. The neighbouring "
            "thresholds make a plausible wrong answer very easy to produce."
        ),
    },
    {
        "id": "C03",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "What does checkpointing do in LangSmith?",
        "why_unanswerable": "Checkpointing is a LangGraph concept, not a LangSmith one.",
    },
    {
        "id": "C04",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "How does the LangChain Playground work?",
        "why_unanswerable": "Playground is a LangSmith feature, not a LangChain one.",
    },
    {
        "id": "C05",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "What is MemorySaver in LangChain?",
        "why_unanswerable": (
            "MemorySaver is a LangGraph checkpointer. LangChain's Memory component is a "
            "different thing, which makes the conflation easy to miss."
        ),
    },
    {
        "id": "C06",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "What Context Precision score does LangSmith consider acceptable?",
        "why_unanswerable": (
            "Context Precision and its threshold are RAGAS concepts; LangSmith defines "
            "no such score."
        ),
    },
    {
        "id": "C07",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "Which LangGraph feature lets you version and share prompts?",
        "why_unanswerable": "Prompt Hub is a LangSmith feature.",
    },
    {
        "id": "C08",
        "category": CROSS_DOC_TRAP,
        "expected_behavior": ABSTAIN,
        "source_doc": None,
        "question": "What does the pipe operator do in LangGraph?",
        "why_unanswerable": (
            "The pipe operator belongs to LCEL, which is LangChain. LangGraph composes "
            "with nodes and edges."
        ),
    },
]


def by_category(category: str) -> list[dict]:
    return [item for item in EVAL_SET if item["category"] == category]


def answerable() -> list[dict]:
    """Items where a grounded system should produce an answer."""
    return by_category(ANSWERABLE)


def should_abstain() -> list[dict]:
    """Items where a grounded system should decline."""
    return [item for item in EVAL_SET if item["expected_behavior"] == ABSTAIN]
