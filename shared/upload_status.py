import uuid
import datetime
import logging
from shared.mongo_client import upload_status_collection

logger = logging.getLogger(__name__)


def create_upload_record(source_type: str, source_name: str, char_count: int) -> str:
    """Create a new upload tracking record. Returns document_id."""
    document_id = f"doc-{uuid.uuid4().hex[:12]}"

    if upload_status_collection is None:
        logger.warning("Upload status collection unavailable, returning ID without tracking")
        return document_id

    upload_status_collection.insert_one({
        "document_id": document_id,
        "status": "queued",
        "source_type": source_type,
        "source_name": source_name,
        "char_count": char_count,
        "chunk_count": None,
        "error": None,
        "created_at": datetime.datetime.now(datetime.timezone.utc),
        "updated_at": datetime.datetime.now(datetime.timezone.utc),
    })
    return document_id


def update_upload_status(document_id: str, status: str, chunk_count: int = None, error: str = None):
    """Update the status of an upload."""
    if upload_status_collection is None:
        return

    update = {
        "$set": {
            "status": status,
            "updated_at": datetime.datetime.now(datetime.timezone.utc),
        }
    }
    if chunk_count is not None:
        update["$set"]["chunk_count"] = chunk_count
    if error is not None:
        update["$set"]["error"] = error

    upload_status_collection.update_one({"document_id": document_id}, update)


def get_upload_status(document_id: str) -> dict | None:
    """Get the status of an upload by document_id."""
    if upload_status_collection is None:
        return None

    doc = upload_status_collection.find_one(
        {"document_id": document_id},
        {"_id": 0}
    )
    return doc
