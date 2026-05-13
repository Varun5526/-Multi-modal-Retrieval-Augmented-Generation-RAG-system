"""
Hybrid search: combines vector search + BM25 keyword search,
fuses results with Reciprocal Rank Fusion, and reranks with CrossEncoder.
"""
import logging
import time
from rank_bm25 import BM25Okapi
from shared.mongo_client import get_collection
from rag_engine.retrieval import vector_search

logger = logging.getLogger(__name__)

# Lazy-loaded cross-encoder for reranking
_reranker = None


def _get_reranker():
    """
    Return CrossEncoder if model weights are locally cached; None otherwise.
    CrossEncoder is disabled until `docker compose up --build` pre-bakes the model
    into the image. Returning None causes _rerank() to use RRF ordering instead.
    """
    global _reranker
    if _reranker is None:
        import os
        # Only load if model weights are already present locally (i.e. baked into image)
        cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
        model_dir = os.path.join(cache_dir, "models--cross-encoder--ms-marco-MiniLM-L-6-v2")
        # Check if the full model (>50MB) is present — not just the 36KB stub
        if os.path.exists(model_dir):
            model_size_kb = sum(
                f.stat().st_size for f in __import__("pathlib").Path(model_dir).rglob("*") if f.is_file()
            ) // 1024
        else:
            model_size_kb = 0

        if model_size_kb >= 50_000:  # Model weights require ~85MB
            try:
                from sentence_transformers import CrossEncoder
                _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", local_files_only=True)
                logger.info(f"[HybridSearch] CrossEncoder reranker loaded from local cache ({model_size_kb//1024}MB)")
            except Exception as e:
                logger.warning(f"[HybridSearch] CrossEncoder load failed: {e}. Using RRF ordering.")
                _reranker = "DISABLED"
        else:
            logger.info(f"[HybridSearch] CrossEncoder model not fully cached ({model_size_kb}KB < 50MB). Using RRF ordering.")
            _reranker = "DISABLED"

    return _reranker if _reranker != "DISABLED" else None


import pickle
import os

INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bm25_index.pkl")

def _bm25_search(query: str, top_k: int = 20) -> list[dict]:
    """BM25 keyword search over MongoDB documents using persistent index."""
    collection = get_collection()
    if collection is None:
        return []

    try:
        # 1. Attempt to load persistent index
        if os.path.exists(INDEX_PATH):
            with open(INDEX_PATH, "rb") as f:
                index_data = pickle.load(f)
                bm25 = index_data["bm25"]
                docs = index_data["docs"]
                logger.info("[HybridSearch] Using persistent BM25 index")
        else:
            # Fallback: Build index on-the-fly (same logic as before)
            logger.warning("[HybridSearch] Persistent BM25 index not found, building on-the-fly...")
            docs_cursor = collection.find(
                {"content": {"$exists": True}},
                {"content": 1, "source": 1, "document_id": 1}
            ).limit(1000)
            docs = list(docs_cursor)
            if not docs:
                return []
            corpus = [doc.get("content", "").lower().split() for doc in docs]
            bm25 = BM25Okapi(corpus)

        # 2. Score query
        query_tokens = query.lower().split()
        scores = bm25.get_scores(query_tokens)

        # 3. Rank and return top-k
        scored_docs = [(docs[i], float(scores[i])) for i in range(len(docs))]
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        results = []
        for doc, score in scored_docs[:top_k]:
            if score > 0:  # Only return relevant hits
                results.append({
                    "content": doc.get("content", ""),
                    "source": doc.get("source"),
                    "document_id": doc.get("document_id"),
                    "bm25_score": score,
                })
        return results

    except Exception as e:
        logger.error(f"[HybridSearch] BM25 search failed: {e}", exc_info=True)
        return []


def _reciprocal_rank_fusion(vector_results: list[dict], bm25_results: list[dict], k: int = 60) -> list[dict]:
    """Merge two ranked lists using Reciprocal Rank Fusion."""
    scores = {}  # content hash -> (score, doc)

    for rank, doc in enumerate(vector_results):
        key = doc.get("content", "")[:100]
        rrf_score = 1.0 / (k + rank + 1)
        if key in scores:
            scores[key] = (scores[key][0] + rrf_score, doc)
        else:
            scores[key] = (rrf_score, doc)

    for rank, doc in enumerate(bm25_results):
        key = doc.get("content", "")[:100]
        rrf_score = 1.0 / (k + rank + 1)
        if key in scores:
            scores[key] = (scores[key][0] + rrf_score, scores[key][1])
        else:
            scores[key] = (rrf_score, doc)

    # Sort by fused score
    fused = sorted(scores.values(), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in fused]


def _rerank(query: str, documents: list[dict], top_k: int = 5) -> list[dict]:
    """Rerank documents using CrossEncoder if available; falls back to RRF ordering."""
    if not documents:
        return []

    reranker = _get_reranker()
    if reranker is None:
        # CrossEncoder not available — use RRF score ordering
        for idx, doc in enumerate(documents[:top_k]):
            doc["rerank_score"] = float(len(documents) - idx)
        return documents[:top_k]

    try:
        pairs = [(query, doc.get("content", "")) for doc in documents]
        scores = reranker.predict(pairs)

        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        results = []
        for doc, score in scored_docs[:top_k]:
            doc["rerank_score"] = float(score)
            results.append(doc)

        return results
    except Exception as e:
        logger.warning(f"[HybridSearch] Reranking failed: {e}, returning RRF results")
        for idx, doc in enumerate(documents[:top_k]):
            doc["rerank_score"] = float(len(documents) - idx)
        return documents[:top_k]


def hybrid_search(query: str, top_k: int = 5) -> tuple[list[dict], dict]:
    """
    Full hybrid search pipeline:
    1. Vector search (semantic) - 30 candidates
    2. BM25 search (keyword)   - 30 candidates
    3. Reciprocal Rank Fusion (k=40)
    4. CrossEncoder reranking (top 20 pool)
    """
    start = time.time()

    # 1. Vector search (Increase to 30 for better recall)
    vector_results = vector_search(query, top_k=30)
    vector_count = len(vector_results)
    logger.info(f"[HybridSearch] Vector search returned {vector_count} results")

    # 2. BM25 keyword search (Increase to 30)
    bm25_results = _bm25_search(query, top_k=30)
    bm25_count = len(bm25_results)
    logger.info(f"[HybridSearch] BM25 search returned {bm25_count} results")

    # 3. Reciprocal Rank Fusion (Lower k=40 to prioritize top ranks)
    fused = _reciprocal_rank_fusion(vector_results, bm25_results, k=40)
    fused_count = len(fused)
    logger.info(f"[HybridSearch] RRF fused {fused_count} unique results")

    # 4. Rerank top-20 with CrossEncoder
    reranked = _rerank(query, fused[:20], top_k=top_k)

    elapsed = time.time() - start
    logger.info(f"[HybridSearch] Completed in {elapsed:.2f}s, returning {len(reranked)} results")

    metrics = {
        "vector_hits": vector_count,
        "bm25_hits": bm25_count,
        "rerank_hits": len(reranked),
        "latency_s": elapsed
    }

    return reranked, metrics

