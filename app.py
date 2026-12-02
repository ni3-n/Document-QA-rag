import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st

from chain import ask, get_llm
from chunker import chunk_documents
from loader import load_files
from vectorstore import build_index

st.set_page_config(page_title="Document QA", page_icon="📄")
st.title("📄 Document QA Chatbot (RAG)")
st.caption("Sentence Transformers + FAISS + LangChain · local Ollama LLM")

st.session_state.setdefault("history", [])   # [(question, answer, sources)]
st.session_state.setdefault("vs", None)

with st.sidebar:
    st.header("1. Upload documents")
    files = st.file_uploader("PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    chunk_size = st.slider("Chunk size", 300, 2000, 800, 50)
    overlap = st.slider("Chunk overlap", 0, 400, 120, 10)
    top_k = st.slider("Chunks to retrieve (k)", 1, 8, 4)
    if st.button("Build index", type="primary", disabled=not files):
        with st.spinner("Reading, chunking and embedding..."):
            docs = load_files([(f.name, f.getvalue()) for f in files])
            if not docs:
                st.error("No text could be extracted (scanned PDF?).")
            else:
                chunks = chunk_documents(docs, chunk_size, overlap)
                st.session_state.vs = build_index(chunks)
                st.session_state.history = []
                st.success(f"Indexed {len(files)} file(s) -> {len(chunks)} chunks")
    if st.button("Clear chat"):
        st.session_state.history = []

for q, a, srcs in st.session_state.history:
    st.chat_message("user").write(q)
    with st.chat_message("assistant"):
        st.write(a)
        with st.expander("Sources"):
            for i, d in enumerate(srcs, 1):
                st.markdown(f"**[{i}] {d.metadata['source']} (page {d.metadata['page']})**")
                st.caption(d.page_content[:400] + ("..." if len(d.page_content) > 400 else ""))

question = st.chat_input("Ask a question about your documents")
if question:
    if st.session_state.vs is None:
        st.warning("Upload documents and click **Build index** first.")
    else:
        st.chat_message("user").write(question)
        with st.spinner("Thinking..."):
            try:
                pairs = [(q, a) for q, a, _ in st.session_state.history]
                answer, srcs = ask(st.session_state.vs, question, pairs, get_llm(), k=top_k)
            except Exception as e:
                st.error(f"LLM call failed. Is Ollama running and the model pulled? ({e})")
                st.stop()
        st.session_state.history.append((question, answer, srcs))
        st.rerun()
