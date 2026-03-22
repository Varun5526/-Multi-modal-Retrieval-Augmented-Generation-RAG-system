import logging
import time
from shared.mongo_client import get_collection
from embedding_worker.services.embedding import generate_query_embedding

logger = logging.getLogger(__name__)

# ── Score threshold: filter low-relevance results ──
MIN_SCORE_THRESHOLD = 0.3



def vector_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Perform vector similarity search in MongoDB Atlas.
    Filters out low-relevance results below score threshold.
    """
    collection = get_collection()
    if collection is None:
        logger.error("[Retrieval] MongoDB collection is not available")
        return []

    start = time.time()
    query_vector = generate_query_embedding(query)
    embed_time = time.time() - start

    try:
        results = list(collection.aggregate([
            {
                "$vectorSearch": {
                    "index": "vector_index",
                    "path": "embedding",
                    "queryVector": query_vector,
                    "numCandidates": 300,
                    "limit": top_k
                }
            },
            {
                "$project": {
                    "content": 1,
                    "score": {"$meta": "vectorSearchScore"},
                    "source": 1,
                    "document_id": 1,
                }
            }
        ]))
    except Exception as e:
        logger.error(f"[Retrieval] Vector search failed: {e}", exc_info=True)
        return []

    # Log score range for debugging
    all_scores = [doc.get("score", 0) for doc in results]
    if all_scores:
        logger.info(f"[Retrieval] Score range: {min(all_scores):.3f} - {max(all_scores):.3f}")

    # Filter by relevance score
    docs = [doc for doc in results if doc.get("score", 0) >= MIN_SCORE_THRESHOLD]

    search_time = time.time() - start
    logger.info(f"[Retrieval] Found {len(docs)}/{len(results)} docs above threshold "
                f"(embed={embed_time:.2f}s, total={search_time:.2f}s)")

    return docs