import requests
import time

BASE_URL = "http://localhost:8000"

# Unique session to force fresh retrieval (no cache)
import uuid
SESSION = f"fresh_{uuid.uuid4().hex[:8]}"

questions = [
    "What is the letter H and what position does it hold in the Latin alphabet?",
    "Tell me about the history and origin of the letter H",
    "What character is H derived from and in what year was the Wikipedia article about H written?",
]

print("=" * 70)
print("  FRESH END-TO-END RAG TEST (Wikipedia: https://en.wikipedia.org/wiki/H)")
print(f"  Session: {SESSION}")
print("=" * 70)

for i, q in enumerate(questions, 1):
    print(f"\nQ{i}: {q}")
    r = requests.post(
        f"{BASE_URL}/query",
        json={"question": q, "session_id": SESSION},
        timeout=120,
    )
    d = r.json()
    print(f"  [OK] Agent    : {d.get('agent')}")
    print(f"  [OK] Latency  : {d.get('latency_ms')}ms")
    print(f"  [OK] Cache Hit: {d.get('cache_hit')}")
    print(f"  [OK] Answer   : {d.get('answer', '')[:500]}")
    print("-" * 70)
    time.sleep(1)

print("\n[DONE] Test complete.")
