"""
CAG (Cache-Augmented Generation): caches frequently-accessed query contexts
to skip vector search for repeated/similar queries.
"""
import hashlib
import datetime
import logging

logger = logging.getLogger(__name__)

_cag_collection = None
_initialized = False


def _get_collection():
    global _cag_collection, _initialized
    if not _initialized:
        try:
            from shared.mongo_client import get_db
            _db = get_db()
            if _db is None:
                raise RuntimeError("MongoDB not available")
            _cag_collection = _db["query_cache"]
            _cag_collection.create_index("query_hash", unique=True, background=True)
            # TTL: 1 hour
            _cag_collection.create_index("cached_at", expireAfterSeconds=3600, background=True)
            _initialized = True
            logger.info("[CAG] Cache collection initialized")
        except Exception as e:
            logger.warning(f"[CAG] Failed to initialize: {e}")
            _initialized = True
    return _cag_collection


def _hash_query(query: str) -> str:
    """Create a normalized hash of the query."""
    normalized = query.strip().lower()
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


def get_cached_context(query: str) -> list[dict] | None:
    """Check if we have cached context for this query. Returns docs list or None."""
    coll = _get_collection()
    if coll is None:
        return None

    query_hash = _hash_query(query)
    try:
        record = coll.find_one({"query_hash": query_hash})
        if record:
            # Increment hit count
            coll.update_one(
                {"query_hash": query_hash},
                {"$inc": {"hit_count": 1}, "$set": {"last_hit": datetime.datetime.now(datetime.timezone.utc)}}
            )
            logger.info(f"[CAG] Cache HIT for query hash {query_hash} (hits={record.get('hit_count', 0) + 1})")
            return record.get("documents", [])
    except Exception as e:
        logger.warning(f"[CAG] Cache lookup failed: {e}")

    return None


def update_cache(query: str, documents: list[dict]):
    """Cache the retrieved documents for a query."""
    coll = _get_collection()
    if coll is None:
        return

    query_hash = _hash_query(query)
    # Strip embeddings from docs to save space
    cached_docs = [
        {k: v for k, v in doc.items() if k != "embedding" and k != "_id"}
        for doc in documents
    ]

    try:
        coll.update_one(
            {"query_hash": query_hash},
            {"$set": {
                "query": query[:200],
                "documents": cached_docs,
                "cached_at": datetime.datetime.now(datetime.timezone.utc),
                "last_hit": datetime.datetime.now(datetime.timezone.utc),
            }, "$inc": {"hit_count": 1}},
            upsert=True,
        )
        logger.debug(f"[CAG] Cached context for query hash {query_hash}")
    except Exception as e:
        logger.warning(f"[CAG] Cache update failed: {e}")
