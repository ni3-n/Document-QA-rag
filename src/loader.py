"""Document ingestion + text extraction for PDF / TXT / MD files."""
import io
from pathlib import Path
from typing import List, Tuple

from langchain_core.documents import Document
from pypdf import PdfReader


def load_bytes(name: str, data: bytes) -> List[Document]:
    """Return one Document per PDF page (or one for a text file)."""
    ext = Path(name).suffix.lower()
    docs = []
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        for i, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(Document(page_content=text, metadata={"source": name, "page": i}))
    elif ext in (".txt", ".md"):
        text = data.decode("utf-8", errors="ignore").strip()
        if text:
            docs.append(Document(page_content=text, metadata={"source": name, "page": 1}))
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return docs


def load_files(files: List[Tuple[str, bytes]]) -> List[Document]:
    docs = []
    for name, data in files:
        docs.extend(load_bytes(name, data))
    return docs


def load_path(path: str) -> List[Document]:
    p = Path(path)
    return load_bytes(p.name, p.read_bytes())
