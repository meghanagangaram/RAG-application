from pathlib import Path
from functools import lru_cache
from uuid import uuid4

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from src.config import CHROMA_DIR, EMBEDDING_MODEL

COLLECTION_NAME = "rag_collection"


@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def embed_texts(model, texts: list[str]) -> list[list[float]]:
    return model.encode(texts, normalize_embeddings=True).tolist()


def get_client(persist_dir: str | Path = CHROMA_DIR) -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=str(persist_dir), settings=Settings(anonymized_telemetry=False))


def create_vector_store(chunks: list, persist_dir: str | Path = CHROMA_DIR):
    client = get_client(persist_dir)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    model = get_embedding_model()
    texts = [doc.page_content for doc in chunks]
    batch_id = str(uuid4())
    metadatas = [
        {
            "source": str(doc.metadata.get("source", "unknown")),
            "chunk_index": int(doc.metadata.get("chunk_index", i)),
            "characters": int(doc.metadata.get("characters", len(doc.page_content))),
            "batch_id": batch_id,
        }
        for i, doc in enumerate(chunks)
    ]
    ids = [f"{batch_id}_{i}" for i in range(len(chunks))]
    embeddings = embed_texts(model, texts)
    collection.add(documents=texts, metadatas=metadatas, ids=ids, embeddings=embeddings)
    print(f"Vector store created at {persist_dir} with {len(chunks)} chunks.")
    return collection


def vector_store_stats(persist_dir: str | Path = CHROMA_DIR) -> dict:
    collection = load_vector_store(persist_dir)
    if collection is None:
        return {"chunks": 0, "sources": []}

    stored = collection.get(include=["metadatas"])
    sources = sorted({
        meta.get("source", "unknown")
        for meta in (stored.get("metadatas") or [])
        if meta
    })
    return {"chunks": collection.count(), "sources": sources}


def load_vector_store(persist_dir: str | Path = CHROMA_DIR):
    persist_path = Path(persist_dir)
    if not persist_path.exists() or not list(persist_path.iterdir()):
        return None
    client = get_client(persist_dir)
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except ValueError:
        return None
