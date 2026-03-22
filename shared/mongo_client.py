import os
import logging
import certifi
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

MONGO_URI = os.getenv("MONGO_URI", "").strip()
DB_NAME = os.getenv("DB_NAME", "rag_db").strip()
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "documents").strip()

_client = None
_db = None

# Module-level collection shortcuts (populated on first successful connection)
collection = None
history_collection = None
upload_status_collection = None
query_cache_collection = None


def _set_globals(db):
    """Populate module-level collection shortcuts after a successful connection."""
    global collection, history_collection, upload_status_collection, query_cache_collection
    collection = db[COLLECTION_NAME]
    history_collection = db["chat_history"]
    upload_status_collection = db["upload_status"]
    query_cache_collection = db["query_cache"]


def get_db():
    global _client, _db

    if _db is not None:
        return _db

    if not MONGO_URI:
        logger.error("CRITICAL: MONGO_URI environment variable is not set")
        return None

    logger.info(f"Initializing MongoDB connection... (URI: {MONGO_URI[:30]}...)")

    # Strategy 1: Standard connection with certifi CA bundle (uses DNS SRV for +srv URIs)
    try:
        _client = MongoClient(
            MONGO_URI,
            serverSelectionTimeoutMS=20000,
            maxPoolSize=100,
            retryWrites=True,
            tlsCAFile=certifi.where(),
        )
        _client.admin.command("ping")
        logger.info("SUCCESS: Connected to MongoDB Atlas (SRV + certifi mode).")
        _db = _client[DB_NAME]
        _set_globals(_db)
        return _db
    except Exception as e1:
        logger.warning(f"[MongoDB] Standard TLS failed ({e1}). Retrying with relaxed TLS...")

    # Strategy 2: Relaxed TLS (bypass certificate verification on restricted networks)
    try:
        if _client:
            try:
                _client.close()
            except Exception:
                pass
        _client = MongoClient(
            MONGO_URI,
            serverSelectionTimeoutMS=20000,
            maxPoolSize=100,
            retryWrites=True,
            tlsAllowInvalidCertificates=True,
        )
        _client.admin.command("ping")
        logger.info("SUCCESS: Connected to MongoDB Atlas (relaxed TLS mode).")
        _db = _client[DB_NAME]
        _set_globals(_db)
        return _db
    except Exception as e2:
        logger.error(f"CRITICAL: MongoDB connection failed: {e2}")
        return None


def get_collection(name=None):
    db = get_db()
    if db is None:
        return None
    return db[name or COLLECTION_NAME]


# Attempt initial connection on module load
get_db()