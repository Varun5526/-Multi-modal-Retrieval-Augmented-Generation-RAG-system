import os
import sys
import json
import logging

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from api.services.rag_service import handle_query

# Suppress noise
logging.getLogger("uvicorn").setLevel(logging.WARNING)
logging.getLogger("google").setLevel(logging.ERROR)

response = handle_query("what is apache airflow", session_id="test-airflow-1")

with open("airflow_result.json", "w", encoding="utf-8") as f:
    json.dump(response, f, indent=2)

print("Saved response to airflow_result.json")
