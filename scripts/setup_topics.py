import os
import logging
from confluent_kafka.admin import AdminClient, NewTopic

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("setup_topics")

KAFKA_SERVER = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:29092")

# Define the topics needed for multi-modal ingestion
TOPICS = [
    "text_upload",
    "media_upload", 
    "video_upload"
]

def setup_topics():
    logger.info(f"Connecting to Kafka at {KAFKA_SERVER}...")
    admin_client = AdminClient({"bootstrap.servers": KAFKA_SERVER})
    
    # Get existing topics
    cluster_metadata = admin_client.list_topics(timeout=10)
    existing_topics = set(cluster_metadata.topics.keys())
    
    new_topics = []
    for topic_name in TOPICS:
        if topic_name in existing_topics:
            logger.info(f"✅ Topic '{topic_name}' already exists.")
        else:
            # Create topic with 1 partition, 1 replica
            # (Increase partitions for higher concurrency in production)
            new_topics.append(NewTopic(topic_name, num_partitions=1, replication_factor=1))
            logger.info(f"⏳ Will create topic '{topic_name}'...")
            
    if new_topics:
        # Request topic creation
        futures = admin_client.create_topics(new_topics)
        for topic_name, future in futures.items():
            try:
                future.result()  # The result itself is None
                logger.info(f"✅ Topic '{topic_name}' created successfully.")
            except Exception as e:
                logger.error(f"❌ Failed to create topic '{topic_name}': {e}")
    else:
        logger.info("🎉 All topics are already set up!")

if __name__ == "__main__":
    setup_topics()
