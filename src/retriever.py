import re
from collections import defaultdict

import chromadb
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.config import MMR_DIVERSITY, RERANKING_MODEL, TOP_K
from src.vector_store import embed_texts, get_embedding_model


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def _stored_documents(collection: chromadb.Collection) -> list[tuple[str, Document]]:
    stored = collection.get()
    ids = stored.get("ids") or []
    texts = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []
    return [
        (doc_id, Document(page_content=text, metadata={**(metadata or {}), "chunk_id": doc_id}))
        for doc_id, text, metadata in zip(ids, texts, metadatas)
    ]


def _dedupe_ranked(results: list[tuple[str, Document, float]]) -> list[tuple[Document, float]]:
    best: dict[str, tuple[Document, float]] = {}
    for doc_id, doc, score in results:
        if doc_id not in best or score > best[doc_id][1]:
            best[doc_id] = (doc, float(score))
    return sorted(best.values(), key=lambda item: item[1], reverse=True)


def _normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    low, high = min(values), max(values)
    if high == low:
        return {key: 1.0 for key in scores}
    return {key: (value - low) / (high - low) for key, value in scores.items()}


def similarity_search(collection: chromadb.Collection, query: str, k: int = TOP_K) -> list[tuple[Document, float]]:
    model = get_embedding_model()
    q_emb = embed_texts(model, [query])[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    ranked = []
    for doc_id, text, meta, dist in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        score = 1.0 / (1.0 + float(dist))
        ranked.append((doc_id, Document(page_content=text, metadata={**(meta or {}), "chunk_id": doc_id}), score))
    return _dedupe_ranked(ranked)[:k]


def keyword_search(collection: chromadb.Collection, query: str, k: int = TOP_K) -> list[tuple[Document, float]]:
    documents = _stored_documents(collection)
    if not documents:
        return []

    tokenized_docs = [_tokenize(doc.page_content) for _, doc in documents]
    bm25 = BM25Okapi(tokenized_docs)
    scores = bm25.get_scores(_tokenize(query))
    ranked = [
        (doc_id, doc, float(score))
        for (doc_id, doc), score in zip(documents, scores)
        if score > 0
    ]
    return _dedupe_ranked(ranked)[:k]


def hybrid_search(collection: chromadb.Collection, query: str, k: int = TOP_K) -> list[tuple[Document, float]]:
    fetch_k = max(k * 3, 10)
    semantic = similarity_search(collection, query, fetch_k)
    keyword = keyword_search(collection, query, fetch_k)

    documents_by_id = {
        doc_id: doc
        for doc_id, doc in _stored_documents(collection)
    }
    semantic_ids = {
        str(doc.metadata.get("chunk_id")): score
        for doc, score in semantic
    }
    keyword_ids = {
        str(doc.metadata.get("chunk_id")): score
        for doc, score in keyword
    }

    semantic_norm = _normalize(semantic_ids)
    keyword_norm = _normalize(keyword_ids)
    combined_scores: defaultdict[str, float] = defaultdict(float)
    for doc_id, score in semantic_norm.items():
        combined_scores[doc_id] += 0.7 * score
    for doc_id, score in keyword_norm.items():
        combined_scores[doc_id] += 0.3 * score

    ranked = [
        (doc_id, documents_by_id[doc_id], score)
        for doc_id, score in combined_scores.items()
        if doc_id in documents_by_id
    ]
    return _dedupe_ranked(ranked)[:k]


def mmr_search(collection: chromadb.Collection, query: str, k: int = TOP_K) -> list[tuple[Document, float]]:
    model = get_embedding_model()
    q_emb = embed_texts(model, [query])[0]
    fetch_k = max(k * 3, 10)
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=fetch_k,
        include=["documents", "metadatas", "embeddings", "distances"],
    )
    texts = results["documents"][0]
    metadatas = results["metadatas"][0]
    all_embs = results["embeddings"][0]
    distances = results["distances"][0]
    selected = _mmr_select(q_emb, all_embs, k, MMR_DIVERSITY)
    ranked = []
    for idx in selected:
        doc_id = results["ids"][0][idx]
        doc = Document(page_content=texts[idx], metadata={**(metadatas[idx] or {}), "chunk_id": doc_id})
        score = 1.0 / (1.0 + float(distances[idx]))
        ranked.append((doc_id, doc, score))
    return _dedupe_ranked(ranked)[:k]


def _mmr_select(query_emb: list[float], doc_embs: list[list[float]], k: int, lambda_mult: float) -> list[int]:
    import numpy as np

    if not doc_embs:
        return []
    q = np.array(query_emb)
    docs = np.array(doc_embs)
    q_norm = q / np.linalg.norm(q)
    docs_norm = docs / np.linalg.norm(docs, axis=1, keepdims=True)
    sim_to_query = docs_norm @ q_norm
    selected = []
    candidates = list(range(len(docs_norm)))
    while len(selected) < k and candidates:
        best_score = -1.0
        best_idx = -1
        for i in candidates:
            sim_q = sim_to_query[i]
            sim_d = max(float(docs_norm[i] @ docs_norm[j]) for j in selected) if selected else 0.0
            score = lambda_mult * sim_q - (1 - lambda_mult) * sim_d
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx >= 0:
            selected.append(best_idx)
            candidates.remove(best_idx)
    return selected


def _load_cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKING_MODEL)


def rerank_documents(query: str, docs_with_scores: list[tuple[Document, float]], top_k: int = TOP_K) -> list[tuple[Document, float]]:
    if not docs_with_scores:
        return []
    try:
        cross_encoder = _load_cross_encoder()
        pairs = [[query, doc.page_content] for doc, _ in docs_with_scores]
        scores = cross_encoder.predict(pairs)
        ranked = sorted(
            [(doc, float(score)) for (doc, _), score in zip(docs_with_scores, scores)],
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:top_k]
    except Exception:
        return sorted(docs_with_scores, key=lambda item: item[1], reverse=True)[:top_k]


def retrieve(
    collection: chromadb.Collection,
    query: str,
    search_type: str = "hybrid",
    rerank: bool = True,
    k: int = TOP_K,
) -> list[tuple[Document, float]]:
    fetch_k = max(k * 2, k)
    if search_type == "similarity":
        docs_with_scores = similarity_search(collection, query, fetch_k)
    elif search_type == "keyword":
        docs_with_scores = keyword_search(collection, query, fetch_k)
    elif search_type == "mmr":
        docs_with_scores = mmr_search(collection, query, fetch_k)
    else:
        docs_with_scores = hybrid_search(collection, query, fetch_k)

    if rerank:
        return rerank_documents(query, docs_with_scores, k)
    return sorted(docs_with_scores, key=lambda item: item[1], reverse=True)[:k]
