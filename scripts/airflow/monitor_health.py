import logging
import os
import sys
import requests

# Add root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import socket

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("airflow_monitoring")

API_URL = "http://host.docker.internal:8000/health"

def monitor_pipeline():
    """Check health of API, MongoDB, and Kafka."""
    logger.info("Starting System Health Check...")
    
    # 1. Check API & MongoDB (via /health)
    try:
        response = requests.get(API_URL, timeout=5)
        if response.status_code == 200:
            health = response.json()
            if health.get("mongodb") == "connected":
                logger.info("API & MongoDB status: HEALTHY")
            else:
                logger.error(f"MongoDB Disconnected! Health response: {health}")
        else:
            logger.error(f"API returned unhealthy status code: {response.status_code}")
    except Exception as e:
        logger.error(f"Failed to reach API server: {e}")

    # 2. Check Kafka via raw socket
    try:
        host = os.environ.get('KAFKA_BOOTSTRAP_SERVERS', 'localhost:29092').split(':')[0]
        port = int(os.environ.get('KAFKA_BOOTSTRAP_SERVERS', 'localhost:29092').split(':')[1])
        s = socket.create_connection((host, port), timeout=5)
        s.close()
        logger.info("Kafka Connection: HEALTHY")
    except Exception as e:
        logger.error(f"Kafka connection error: {e}")

    logger.info("Monitoring check completed.")

if __name__ == "__main__":
    monitor_pipeline()
