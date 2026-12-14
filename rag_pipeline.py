"""
rag_pipeline.py  —  LangChain RAG Pipeline
============================================
Usage:
    python rag_pipeline.py          # build index + answer a sample question
    python rag_pipeline.py rebuild  # force rebuild the vector store

Public API:
    build_vectorstore(docs_dir)  -> FAISS
    load_vectorstore()           -> FAISS
    build_rag_chain(vectorstore) -> Runnable
    ask(chain, question)         -> dict {answer, sources}
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

DOCS_DIR = Path("data/sample_docs")
INDEX_DIR = Path("data/faiss_index")

# Gemini through langchain-google-genai: an API key or Vertex AI, chosen by env
# (see .env.example). Rebuild the index after changing the embedding model.
RAG_MODEL = os.getenv("RAG_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "gemini-embedding-001")


def embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


def chat_model() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=RAG_MODEL, temperature=0)

# The first prompt ended with "If unsure, say so." Gemini sometimes replied
# with that sentence alone, and it answered questions that pinned a feature on
# the wrong product (MemorySaver "in LangChain"). This version drops that
# sentence and names the cross-product case. Asking for complete sentences keeps
# answers from shrinking to fragments, which cost answer_relevancy in v1.
PROMPT = ChatPromptTemplate.from_template(
    "Answer the question in complete sentences, using only the context below.\n"
    "If the context does not answer the question exactly as asked, reply that "
    "the context does not say. That includes a question that places a feature, "
    "setting or number in a different product than the context does: do not "
    "answer with the other product's details.\n"
    "\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)


def build_vectorstore(docs_dir: str | Path = DOCS_DIR) -> FAISS:
    loader = DirectoryLoader(str(docs_dir), glob="*.txt", loader_cls=TextLoader,
                             loader_kwargs={"encoding": "utf-8"})
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    vectorstore = FAISS.from_documents(chunks, embeddings())
    vectorstore.save_local(str(INDEX_DIR))
    print(f"Vector store built: {len(chunks)} chunks from {len(docs)} docs -> {INDEX_DIR}")
    return vectorstore


def load_vectorstore() -> FAISS:
    return FAISS.load_local(str(INDEX_DIR), embeddings(), allow_dangerous_deserialization=True)


def build_rag_chain(vectorstore: FAISS):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | chat_model()
        | StrOutputParser()
    )
    return chain, retriever


def ask(chain, retriever, question: str) -> dict:
    answer = chain.invoke(question)
    source_docs = retriever.invoke(question)
    sources = list({d.metadata.get("source", "unknown") for d in source_docs})
    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    rebuild = len(sys.argv) > 1 and sys.argv[1] == "rebuild"

    if rebuild or not (INDEX_DIR / "index.faiss").exists():
        vs = build_vectorstore()
    else:
        vs = load_vectorstore()
        print(f"Loaded existing vector store from {INDEX_DIR}")

    chain, retriever = build_rag_chain(vs)

    questions = [
        "What is LCEL and how does it work?",
        "How does RAGAS measure faithfulness?",
        "What environment variables does LangSmith need?",
        "What is a MemorySaver in LangGraph?",
    ]

    for q in questions:
        result = ask(chain, retriever, q)
        print(f"\nQ: {q}")
        print(f"A: {result['answer']}")
        print(f"Sources: {result['sources']}")
        print("-" * 60)
