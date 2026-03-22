import os
import sys
import logging

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from api.services.rag_service import handle_query

# Suppress some noise for the clean test output
logging.getLogger("uvicorn").setLevel(logging.WARNING)

print("🚀 Starting End-to-End Query Test...")
print("Q: Hi there! Can you explain your system architecture at a high level?")

try:
    response = handle_query("Hi there! Can you explain your system architecture at a high level?", session_id="test-session-456")
    
    print("\n" + "="*50)
    print("✅ RAG PIPELINE SUCCESSFUL")
    print("="*50)
    print(f"🧠 Agent Selected : {response.get('agent')}")
    print(f"⏱️  Latency        : {response.get('latency_ms', 0):.0f} ms")
    print(f"🔄 Cache Hit      : {response.get('cache_hit', False)}")
    
    print("\n📝 Final Drafted Answer:")
    print("-" * 50)
    print(response.get("answer"))
    print("-" * 50)
except Exception as e:
    print(f"\n❌ Pipeline failed: {e}")



