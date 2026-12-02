# Document QA Chatbot using RAG

Chat with your own PDF / text documents. Answers are grounded in the uploaded files and include source citations. Runs locally: embeddings via Sentence Transformers, LLM via Ollama.

## Features
- Multi-document upload (PDF, TXT, MD) with page-level metadata
- Text extraction and preprocessing, configurable chunk size and overlap
- Sentence Transformers embeddings (`all-MiniLM-L6-v2`) and FAISS vector search
- Conversational Q&A: follow-up questions are rewritten into standalone queries using chat history
- Source citations (file, page, chunk text) for every answer

## Setup
```bash
python -m venv venv
venv\Scripts\activate            # Windows (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt

# install Ollama from https://ollama.com then:
ollama pull llama3.2
```
The first run downloads the embedding model (~90 MB).

## Run
```bash
streamlit run app.py
```
Upload files in the sidebar (try `data/sample.txt`), click **Build index**, then ask e.g. *"How many sick leave days do I get?"*, then a follow-up like *"And do I need a certificate?"*.

## Architecture
```
files -> loader (pypdf) -> preprocess + chunk -> embeddings -> FAISS
question + history -> condense -> top-k retrieval -> LLM (Ollama) -> answer + citations
```
Set another model with the `OLLAMA_MODEL` environment variable.

## Project structure
```
app.py                Streamlit UI
src/loader.py         ingestion and text extraction
src/chunker.py        preprocessing and chunking
src/vectorstore.py    embeddings + FAISS
src/chain.py          conversational RAG
```
