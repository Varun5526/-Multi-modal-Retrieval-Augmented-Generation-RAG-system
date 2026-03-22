from fastapi import APIRouter, HTTPException
from shared.upload_status import get_upload_status

router = APIRouter()


@router.get("/upload-status/{document_id}")
def check_upload_status(document_id: str):
    status = get_upload_status(document_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Document not found")

    # Convert datetime to string for JSON serialization
    if status.get("created_at"):
        status["created_at"] = str(status["created_at"])
    if status.get("updated_at"):
        status["updated_at"] = str(status["updated_at"])

    return status


@router.get("/stats")
def get_system_stats():
    from shared.mongo_client import get_collection
    collection = get_collection()
    if collection is None:
        return {"total_docs": 0, "sources": []}
    
    try:
        print(f"DEBUG: Stats check triggering for {collection.database.name}.{collection.name}")
        total = collection.count_documents({})
        # Get unique sources
        sources = collection.distinct("source")
        print(f"DEBUG: Stats result: {total} documents found")
        return {
            "total_docs": total,
            "sources": sources
        }
    except Exception as e:
        logger.error(f"Stats check failed: {e}")
        return {"total_docs": 0, "error": str(e)}

