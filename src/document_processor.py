import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def clean_text(text: str) -> str:
    """Normalize extracted document text before chunking and embedding."""
    text = text.replace("\x00", " ")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E]", "", text)
    text = re.sub(r"[_=*#]{3,}", " ", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def load_documents(data_dir: str | Path = DATA_DIR) -> list[Document]:
    data_path = Path(data_dir)
    if not data_path.exists():
        data_path.mkdir(parents=True, exist_ok=True)
        return []

    docs = []
    if list(data_path.glob("*.pdf")):
        pdf_loader = DirectoryLoader(
            str(data_path), glob="*.pdf", loader_cls=PyPDFLoader, use_multithreading=True
        )
        docs.extend(pdf_loader.load())

    if list(data_path.glob("*.txt")):
        txt_loader = DirectoryLoader(
            str(data_path), glob="*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
        )
        docs.extend(txt_loader.load())

    for doc in docs:
        doc.page_content = clean_text(doc.page_content)

    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    for index, chunk in enumerate(chunks):
        chunk.page_content = clean_text(chunk.page_content)
        chunk.metadata = {
            **(chunk.metadata or {}),
            "chunk_index": index,
            "characters": len(chunk.page_content),
        }
    return [chunk for chunk in chunks if chunk.page_content]


def process_documents(data_dir: str | Path = DATA_DIR) -> list[Document]:
    docs = load_documents(data_dir)
    if not docs:
        print("No documents found in data/ directory.")
        print("Place .txt or .pdf files in the data/ folder and re-run.")
        return []
    chunks = chunk_documents(docs)
    print(f"Loaded {len(docs)} document(s), split into {len(chunks)} chunks.")
    return chunks
