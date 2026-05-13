import requests
import json
import time

BASE_URL = "http://localhost:8000"
SESSION = "test_wiki_H"

queries = [
    "What is the letter H?",
    "What are the uses of H in science and chemistry?",
    "What does H represent in the periodic table?",
]

print("=" * 65)
print("   END-TO-END RAG TEST — Wikipedia: Letter H")
print("=" * 65)

for i, q in enumerate(queries, 1):
    print(f"\nQ{i}: {q}")
    start = time.time()
    r = requests.post(
        f"{BASE_URL}/query",
        json={"question": q, "session_id": SESSION},
        timeout=90,
    )
    elapsed = time.time() - start
    data = r.json()

    agent = data.get("agent", "?")
    latency = data.get("latency_ms", "?")
    cache = data.get("cache_hit", False)
    sources = data.get("sources", [])
    answer = data.get("answer", "NO ANSWER")

    print(f"   Agent   : {agent}")
    print(f"   Latency : {elapsed:.2f}s  (server: {latency}ms)")
    print(f"   Cache   : {cache}")
    print(f"   Sources : {sources}")
    print(f"   Answer  : {answer[:500]}")
    print("-" * 65)

print("\nTest complete.")
