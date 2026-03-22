"""
Image worker: processes image uploads from the media_upload Kafka topic.
Uses Gemini Embedding 2 for native multimodal image embeddings
+ Gemini Vision for text description (stored alongside for search).
"""
import sys
import os
import time
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("image_worker")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.kafka_client import get_consumer, TOPIC_MEDIA_UPLOAD
from embedding_worker.services.embedding import generate_image_embedding, generate_embeddings_batch
from shared.mongo_client import get_collection
collection = get_collection()
from shared.upload_status import update_upload_status

TOPIC = TOPIC_MEDIA_UPLOAD


def _describe_image(image_bytes: bytes, mime_type: str) -> str:
    """Get a text description of the image using Gemini Vision."""
    import google.generativeai as genai

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.0-flash")

    response = model.generate_content([
        "Describe this image in detail. Include all visible text, objects, colors, and layout.",
        {"mime_type": mime_type, "data": image_bytes}
    ])
    return response.text


def _process_image(message_value: dict, document_id: str):
    """Process image: native multimodal embedding + text description for search."""
    logger.info(f"Received image document (id={document_id})")

    if document_id:
        update_upload_status(document_id, "processing")

    start = time.time()

    image_path = message_value.get("content", "")
    metadata = message_value.get("metadata", {})
    filename = metadata.get("filename", "unknown_image")
    mime_type = metadata.get("mime_type", "image/png")

    # Read image from disk (bypasses Kafka size limits)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found at {image_path}")

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    try:
        # 1. Native multimodal embedding (image → vector directly)
        image_embedding = generate_image_embedding(image_bytes, mime_type)
        logger.info(f"Generated native image embedding ({len(image_embedding)} dims)")

        # 2. Text description for keyword search
        description = _describe_image(image_bytes, mime_type)
        logger.info(f"Image described: {len(description)} chars")

        # 3. Text embedding of description (for hybrid search)
        text_embeddings = generate_embeddings_batch([description])

        if collection is None:
            raise RuntimeError("MongoDB collection unavailable")

        # Store both: image embedding + text description embedding
        docs = [
            {
                "content": description,
                "embedding": image_embedding,  # Native multimodal vector
                "source": filename,
                "content_type": "image",
                "document_id": document_id,
                "chunk_index": 0,
                "char_count": len(description),
                "is_multimodal": True
            },
            {
                "content": description,
                "embedding": text_embeddings[0],  # Text-based vector for hybrid search
                "source": filename,
                "content_type": "image_text",
                "document_id": document_id,
                "chunk_index": 1,
                "char_count": len(description),
            }
        ]
        collection.insert_many(docs)

        elapsed = time.time() - start
        logger.info(f"Processed image in {elapsed:.2f}s (id={document_id})")

        if document_id:
            update_upload_status(document_id, "completed", chunk_count=2)

    finally:
        # Securely delete the temporary file after processing
        if os.path.exists(image_path):
            os.remove(image_path)
            logger.info(f"Cleaned up temp image: {image_path}")


def start_image_worker():
    logger.info(f"Image worker started... Listening on topic '{TOPIC}'")

    consumer = get_consumer([TOPIC], group_id="image_workers")

    for message in consumer:
        document_id = message.value.get("document_id")
        content_type = message.value.get("content_type", "text")
        try:
            if content_type == "image":
                _process_image(message.value, document_id)
            else:
                logger.warning(f"Unexpected content type {content_type} on {TOPIC}")
        except Exception as e:
            logger.error(f"Error processing image message: {e}", exc_info=True)
            if document_id:
                update_upload_status(document_id, "failed", error=str(e))


if __name__ == "__main__":
    start_image_worker()
