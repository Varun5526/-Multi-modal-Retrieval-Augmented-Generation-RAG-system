import requests
import json

data = {
    "content": "Gemini is a multimodal AI model developed by Google DeepMind. It serves as the core intelligence behind the RAG Kafka Chatbot's routing, transcription, and embedding mechanisms."
}

try:
    response = requests.post(
        "http://localhost:8000/upload",
        json=data,
        headers={"Content-Type": "application/json"}
    )
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
except Exception as e:
    print(f"Error: {e}")
