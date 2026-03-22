import sys
import os
import time
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("text_worker")

# Ensure the root directory is accessible
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.kafka_client import get_consumer, TOPIC_TEXT_UPLOAD
from embedding_worker.services.chunking import chunk_text
from embedding_worker.services.embedding import generate_embeddings_batch
from shared.mongo_client import get_collection

collection = get_collection()
from shared.upload_status import update_upload_status

TOPIC = TOPIC_TEXT_UPLOAD

def _process_text(message_value: dict, document_id: str):
    """Process document (text/pdf/url): chunk per page (if present) -> embed -> store."""
    content = message_value["content"]
    content_type = message_value.get("content_type", "text")
    metadata = message_value.get("metadata", {})
    
    logger.info(f"Received {content_type} document (id={document_id})")

    if document_id:
        update_upload_status(document_id, "processing")

    start = time.time()
    all_docs = []
    
    # CASE 1: PDF (paged content)
    if content_type == "pdf" and isinstance(content, list):
        for page in content:
            page_text = page["text"]
            page_label = page["page_label"]
            
            # Chunk within this page
            chunks = chunk_text(page_text)
            if not chunks:
                continue
                
            embeddings = generate_embeddings_batch(chunks)
            
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                all_docs.append({
                    "content": chunk,
                    "embedding": embedding,
                    "source": metadata.get("filename") or "pdf_upload",
                    "content_type": content_type,
                    "document_id": document_id,
                    "page_number": page_label,
                    "chunk_index": i,
                    "char_count": len(chunk)
                })
    
    # CASE 2: Text/URL (single string)
    else:
        text = str(content)
        chunks = chunk_text(text)
        if chunks:
            embeddings = generate_embeddings_batch(chunks)
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                all_docs.append({
                    "content": chunk,
                    "embedding": embedding,
                    "source": metadata.get("url") or metadata.get("filename") or "manual_text",
                    "content_type": content_type,
                    "document_id": document_id,
                    "chunk_index": i,
                    "char_count": len(chunk)
                })

    # 2. Batch store in MongoDB
    if all_docs:
        if collection is None:
            raise RuntimeError("MongoDB collection unavailable")
        collection.insert_many(all_docs)
    
    elapsed = time.time() - start
    logger.info(f"Processed {len(all_docs)} chunks in {elapsed:.2f}s (id={document_id})")

    if document_id:
        update_upload_status(document_id, "completed", chunk_count=len(all_docs))


def start_text_worker():
    logger.info(f"Text worker started... Listening on topic '{TOPIC}'")

    consumer = get_consumer([TOPIC], group_id="text_workers")

    for message in consumer:
        document_id = message.value.get("document_id")
        content_type = message.value.get("content_type", "text")
        
        try:
            if content_type in ("text", "pdf", "url"):
                _process_text(message.value, document_id)
            else:
                logger.warning(f"Unexpected content type {content_type} on {TOPIC}")
        except Exception as e:
            logger.error(f"Error processing message: {e}", exc_info=True)
            if document_id:
                update_upload_status(document_id, "failed", error=str(e))


if __name__ == "__main__":
    start_text_worker()
