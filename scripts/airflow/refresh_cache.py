import logging
import os
import sys
from datetime import datetime, timedelta

# Add root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from shared.mongo_client import get_db
from rag_engine.hybrid_search import hybrid_search

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("airflow_cag_refresh")

def refresh_cag_cache():
    """Find top recurring queries and refresh their cached context."""
    logger.info("Starting CAG Cache Refresh...")
    db = get_db()
    
    # 1. Find top queries in the last 24 hours from chat_history
    pipeline = [
        {"$match": {
            "timestamp": {"$gt": datetime.utcnow() - timedelta(days=1)},
            "query": {"$type": "string", "$ne": ""}
        }},
        {"$group": {"_id": "$query", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
        {"$limit": 10}
    ]
    
    history_col = db["chat_history"]
    top_queries = list(history_col.aggregate(pipeline))
    
    if not top_queries:
        logger.info("No queries found in history to refresh.")
        return

    cache_col = db["query_cache"]
    
    for item in top_queries:
        query = item.get("_id")
        if not query or not str(query).strip():
            continue
            
        logger.info(f"Refreshing cache for top query: '{query}' ({item['count']} hits)")
        
        # Run hybrid search to get fresh context
        results, _ = hybrid_search(query)
        
        # Update cache
        cache_col.update_one(
            {"query": query.lower().strip()},
            {
                "$set": {
                    "results": results,
                    "updated_at": datetime.utcnow(),
                    "refresh_count": item["count"]
                }
            },
            upsert=True
        )
    
    logger.info("CAG Cache Refresh completed.")

if __name__ == "__main__":
    refresh_cag_cache()
