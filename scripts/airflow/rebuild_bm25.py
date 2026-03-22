import logging
import os
import sys
import pickle
from rank_bm25 import BM25Okapi

# Add root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from shared.mongo_client import get_collection
collection = get_collection()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("airflow_bm25_rebuild")

INDEX_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "rag_engine", "bm25_index.pkl")

def rebuild_bm25_index():
    """Fetch all docs from MongoDB and rebuild the persistent BM25 index."""
    logger.info("Starting BM25 Index Rebuild...")
    
    if collection is None:
        logger.error("MongoDB not connected.")
        return

    # 1. Fetch all text segments
    docs_cursor = collection.find(
        {"content": {"$exists": True}},
        {"content": 1, "source": 1, "document_id": 1, "chunk_index": 1}
    )
    docs = list(docs_cursor)
    
    if not docs:
        logger.warning("No documents found in MongoDB to index.")
        return

    logger.info(f"Indexing {len(docs)} document segments...")

    # 2. Build BM25 index
    corpus = [doc.get("content", "").lower().split() for doc in docs]
    bm25 = BM25Okapi(corpus)

    # 3. Save index and docs map to disk
    with open(INDEX_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "docs": docs}, f)
    
    logger.info(f"BM25 Index saved successfully to {INDEX_PATH}")

if __name__ == "__main__":
    rebuild_bm25_index()
