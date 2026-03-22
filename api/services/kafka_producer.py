import json
import logging
from shared.kafka_client import get_producer, TOPIC_MAP, TOPIC_TEXT_UPLOAD

logger = logging.getLogger(__name__)


def send_document_event(text: str, document_id: str = None, content_type: str = "text", metadata: dict = None):
    """Send a document event to the appropriate Kafka topic based on content_type."""
    producer = get_producer()

    topic = TOPIC_MAP.get(content_type, TOPIC_TEXT_UPLOAD)

    event = {
        "content": text,
        "content_type": content_type,
    }
    if document_id:
        event["document_id"] = document_id
    if metadata:
        event["metadata"] = metadata

    try:
        producer.produce(
            topic,
            value=json.dumps(event).encode("utf-8"),
        )
        producer.flush(timeout=10)
        logger.info(f"[KafkaProducer] Sent to '{topic}' (type={content_type}, id={document_id})")
    except Exception as e:
        logger.error(f"Failed to send document to Kafka: {e}", exc_info=True)
        raise RuntimeError(f"Failed to send document to Kafka: {e}") from e
