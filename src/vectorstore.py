"""Sentence Transformers embeddings + FAISS vector store."""
from functools import lru_cache
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL, encode_kwargs={"normalize_embeddings": True})


def build_index(chunks: List[Document]) -> FAISS:
    return FAISS.from_documents(chunks, get_embeddings())


def save_index(vs: FAISS, folder: str):
    vs.save_local(folder)


def load_index(folder: str) -> FAISS:
    return FAISS.load_local(folder, get_embeddings(), allow_dangerous_deserialization=True)
