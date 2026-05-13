import datetime
from shared.mongo_client import history_collection


def save_chat(session_id: str, user_msg: str, reply: str):
    """Save a user-assistant exchange to chat history."""
    if history_collection is None:
        return

    history_collection.insert_many([
        {
            "session_id": session_id,
            "role": "user",
            "content": user_msg,
            "timestamp": datetime.datetime.now(datetime.timezone.utc)
        },
        {
            "session_id": session_id,
            "role": "assistant",
            "content": reply,
            "timestamp": datetime.datetime.now(datetime.timezone.utc)
        }
    ])


def get_chat_history(session_id: str, limit: int = 10):
    """Retrieve the last N messages for a session in chronological order."""
    if history_collection is None:
        return []

    cursor = history_collection.find(
        {"session_id": session_id}
    ).sort("timestamp", -1).limit(limit)

    messages = list(cursor)[::-1]  # Reverse to chronological
    return messages


def clear_history(session_id: str):
    """Delete all messages for a given session."""
    if history_collection is None:
        return 0

    result = history_collection.delete_many({"session_id": session_id})
    return result.deleted_count
