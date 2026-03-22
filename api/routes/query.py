from fastapi import APIRouter
from pydantic import BaseModel
from api.services.rag_service import handle_query
from shared.chat_memory import get_chat_history, clear_history
from typing import Optional

router = APIRouter()


class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = "default_session"


@router.post("/query")
def query_rag(request: QueryRequest):
    result = handle_query(request.question, request.session_id)
    return result


@router.get("/history/{session_id}")
def get_history(session_id: str):
    messages = get_chat_history(session_id, limit=50)
    # Clean MongoDB ObjectIds for JSON serialization
    clean_messages = []
    for msg in messages:
        clean_messages.append({
            "role": msg.get("role", "unknown"),
            "content": msg.get("content", ""),
            "timestamp": str(msg.get("timestamp", ""))
        })
    return {"session_id": session_id, "messages": clean_messages}


@router.delete("/history/{session_id}")
def delete_history(session_id: str):
    count = clear_history(session_id)
    return {"status": f"Deleted {count} messages", "session_id": session_id}