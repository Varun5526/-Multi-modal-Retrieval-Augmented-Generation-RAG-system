import os
import logging
import json
from confluent_kafka import Producer, Consumer, KafkaError
from dotenv import load_dotenv

load_dotenv(override=True)

logger = logging.getLogger(__name__)

KAFKA_SERVER = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")

# ── Topic constants ──
TOPIC_TEXT_UPLOAD = "text_upload"
TOPIC_MEDIA_UPLOAD = "media_upload"
TOPIC_VIDEO_UPLOAD = "video_upload"

# Map content types to topics
TOPIC_MAP = {
    "text": TOPIC_TEXT_UPLOAD,
    "pdf": TOPIC_TEXT_UPLOAD,
    "url": TOPIC_TEXT_UPLOAD,
    "image": TOPIC_MEDIA_UPLOAD,
    "video": TOPIC_VIDEO_UPLOAD,
}

# Singleton producer
_producer = None


def _delivery_report(err, msg):
    """Called once for each message produced to indicate delivery result."""
    if err is not None:
        logger.error(f"Kafka delivery failed: {err}")


def get_producer() -> Producer:
    """Get or create a singleton Kafka producer."""
    global _producer
    if _producer is None:
        _producer = Producer({
            "bootstrap.servers": KAFKA_SERVER,
            "acks": "all",
            "retries": 3,
            "message.max.bytes": 10485760,
        })
        logger.info(f"Kafka producer connected to {KAFKA_SERVER}")
    return _producer


class ConfluentConsumerWrapper:
    """Wrapper to make confluent-kafka consumer iterable like kafka-python."""

    def __init__(self, topics, group_id: str = "embedding_workers"):
        if isinstance(topics, str):
            topics = [topics]
        self._consumer = Consumer({
            "bootstrap.servers": KAFKA_SERVER,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": True,
            "auto.commit.interval.ms": 1000,
        })
        self._consumer.subscribe(topics)
        logger.info(f"Kafka consumer subscribed to {topics} (group={group_id})")

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            msg = self._consumer.poll(timeout=1.0)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                logger.error(f"Kafka consumer error: {msg.error()}")
                continue
            # Parse the message value and wrap in a simple object
            return _MessageWrapper(msg)

    def close(self):
        self._consumer.close()


class _MessageWrapper:
    """Simple wrapper to match kafka-python message interface."""

    def __init__(self, msg):
        self.value = json.loads(msg.value().decode("utf-8"))
        self.topic = msg.topic()
        self.partition = msg.partition()
        self.offset = msg.offset()


def get_consumer(topics, group_id: str = "embedding_workers") -> ConfluentConsumerWrapper:
    """Create a Kafka consumer for given topic(s)."""
    return ConfluentConsumerWrapper(topics, group_id=group_id)
