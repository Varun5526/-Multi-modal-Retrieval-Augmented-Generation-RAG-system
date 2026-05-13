import requests
import json
import time

print("Testing RAG Query Pipeline...")

data = {
    "question": "What is the core intelligence behind the RAG Kafka Chatbot?",
    "session_id": "test_session_123"
}

try:
    start_time = time.time()
    response = requests.post(
        "http://localhost:8000/query",
        json=data,
        headers={"Content-Type": "application/json"}
    )
    elapsed = time.time() - start_time
    
    print(f"Status Code: {response.status_code}")
    print(f"Latency: {elapsed:.2f}s")
    
    if response.status_code == 200:
        res_json = response.json()
        print("\n--- RAG Response ---")
        print(res_json.get("answer", "No answer provided."))
        print("\n--- Metadata ---")
        print(f"Agent: {res_json.get('agent')}")
        print(f"Cache Hit: {res_json.get('cache_hit')}")
        print(f"Sources: {res_json.get('sources')}")
    else:
        print(f"Response: {response.text}")

except Exception as e:
    print(f"Error: {e}")
