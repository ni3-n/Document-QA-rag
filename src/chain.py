"""Conversational RAG: condense question -> retrieve -> answer with citations."""
import os
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_ollama import ChatOllama

MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")


def get_llm():
    return ChatOllama(model=MODEL, temperature=0)


def _history_text(history: List[Tuple[str, str]], n: int = 4) -> str:
    return "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-n:])


def condense(llm, question: str, history: List[Tuple[str, str]]) -> str:
    if not history:
        return question
    prompt = ("Rewrite the follow-up question as a standalone question using the chat history. "
              "Reply with the question only.\n\n"
              f"Chat history:\n{_history_text(history)}\n\nFollow-up: {question}\nStandalone question:")
    return llm.invoke(prompt).content.strip() or question


def ask(vs, question: str, history: List[Tuple[str, str]], llm=None, k: int = 4):
    """Returns (answer, source_documents)."""
    llm = llm or get_llm()
    standalone = condense(llm, question, history)
    docs: List[Document] = vs.similarity_search(standalone, k=k)
    context = "\n\n".join(
        f"[{i}] (source: {d.metadata.get('source')}, page {d.metadata.get('page')})\n{d.page_content}"
        for i, d in enumerate(docs, 1))
    prompt = ("Answer the question using ONLY the context below. Cite sources inline like [1], [2]. "
              "If the answer is not in the context, say \"I could not find this in the documents.\"\n\n"
              f"Context:\n{context}\n\nQuestion: {standalone}\nAnswer:")
    return llm.invoke(prompt).content.strip(), docs
