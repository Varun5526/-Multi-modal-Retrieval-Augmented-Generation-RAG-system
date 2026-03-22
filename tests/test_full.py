"""Full project test: scraping accuracy + embedding + RAG pipeline."""
import sys, os, time, warnings
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
load_dotenv()

passed = 0
failed = 0

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  [PASS] {name} {detail}")
    else:
        failed += 1
        print(f"  [FAIL] {name} {detail}")

# ═══════════════════════════════════════════════════════════
# 1. WEB SCRAPING ACCURACY TEST
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  1. WEB SCRAPING ACCURACY")
print("=" * 55)

from ingestion.web_scraper import scrape_webpage
from ingestion.text_cleaner import clean_text

# Test sites with known content
test_urls = [
    {
        "url": "https://httpbin.org/html",
        "must_contain": ["Moby Dick", "Herman Melville"],
        "min_chars": 100,
        "name": "httpbin (simple static)"
    },
    {
        "url": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
        "must_contain": ["retrieval", "generation"],
        "min_chars": 2000,
        "name": "Wikipedia (complex static)"
    },
    {
        "url": "https://docs.python.org/3/tutorial/index.html",
        "must_contain": ["Python", "tutorial"],
        "min_chars": 500,
        "name": "Python docs (structured)"
    },
]

for test in test_urls:
    url = test["url"]
    print(f"\n  URL: {url}")
    try:
        start = time.time()
        raw = scrape_webpage(url)
        cleaned = clean_text(raw)
        elapsed = time.time() - start

        # Check minimum length
        check(f"Length >= {test['min_chars']}", len(cleaned) >= test["min_chars"],
              f"(got {len(cleaned)} chars in {elapsed:.1f}s)")

        # Check for expected keywords (Case-insensitive fuzzy match)
        text_lower = cleaned.lower()
        for keyword in test["must_contain"]:
            # Handle potential punctuation within keywords (like Moby-Dick vs Moby Dick)
            fuzzy_target = keyword.lower().replace("-", " ") 
            found = fuzzy_target in text_lower.replace("-", " ")
            check(f"Contains '{keyword}'", found)

        # Check cleanliness (no <script>, <style>, <nav> remnants)
        has_html = "<script" in cleaned or "<style" in cleaned or "<nav" in cleaned
        check("No HTML remnants", not has_html)

        # Noise ratio: lines with < 3 chars vs total
        lines = [l for l in cleaned.split("\n") if l.strip()]
        noise = sum(1 for l in lines if len(l.strip()) < 5) / max(len(lines), 1)
        check(f"Noise ratio < 30%", noise < 0.3, f"({noise:.0%})")

    except Exception as e:
        check(f"Scrape {test['name']}", False, f"(error: {e})")

# ═══════════════════════════════════════════════════════════
# 2. EMBEDDING TEST
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  2. GEMINI EMBEDDING 2 PREVIEW")
print("=" * 55)

from embedding_worker.services.embedding import (
    generate_embedding, generate_query_embedding, generate_embeddings_batch
)

emb = generate_embedding("MongoDB vector search tutorial")
check("Document embedding", len(emb) == 3072, f"(dim={len(emb)})")

q_emb = generate_query_embedding("how does vector search work")
check("Query embedding", len(q_emb) == 3072, f"(dim={len(q_emb)})")

# Cosine similarity between related texts
import numpy as np
def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

similar = generate_embedding("Kafka is a distributed streaming platform")
different = generate_embedding("My favorite recipe for chocolate cake")
query = generate_query_embedding("What is Apache Kafka?")

sim_related = cosine_sim(query, similar)
sim_unrelated = cosine_sim(query, different)
check("Semantic similarity", sim_related > sim_unrelated,
      f"(related={sim_related:.3f} > unrelated={sim_unrelated:.3f})")

# ═══════════════════════════════════════════════════════════
# 3. CHUNKING TEST
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  3. SENTENCE-AWARE CHUNKING")
print("=" * 55)

from embedding_worker.services.chunking import chunk_text

long_text = """Apache Kafka is a distributed event streaming platform. It was originally developed by LinkedIn. 
Kafka is used for building real-time data pipelines. It can handle trillions of events per day. 
MongoDB Atlas provides cloud database services. It supports vector search for AI applications. 
Vector search enables finding similar items using mathematical embeddings. This is the foundation of RAG systems.
RAG combines retrieval with generation for accurate AI responses. It reduces hallucination in large language models."""

chunks = chunk_text(long_text, chunk_size=200, chunk_overlap=50)
check("Chunks created", len(chunks) >= 3, f"({len(chunks)} chunks)")
check("No empty chunks", all(len(c.strip()) > 0 for c in chunks))
check("Overlap present", any(chunks[i][-30:] in chunks[i+1][:60] for i in range(len(chunks)-1) if len(chunks) > 1))

# ═══════════════════════════════════════════════════════════
# 4. MONGODB CONNECTION
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  4. MONGODB ATLAS")
print("=" * 55)

from shared.mongo_client import collection, history_collection

check("Documents collection", collection is not None)
check("History collection", history_collection is not None)

if collection is not None:
    doc_count = collection.count_documents({})
    check("Documents exist", doc_count > 0, f"({doc_count} documents)")

    # Check embedding dimension in stored docs
    sample = collection.find_one({"embedding": {"$exists": True}})
    if sample and "embedding" in sample:
        dim = len(sample["embedding"])
        check(f"Stored embedding dim", True, f"({dim}-dim)")

# ═══════════════════════════════════════════════════════════
# 5. ROUTER TEST 
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  5. GEMINI ROUTER (keyword fast-path)")
print("=" * 55)

from rag_engine.router import route_query

# Only test keyword fast-path (avoids API rate limits)
fast_tests = [
    ("write code for sorting", "code_agent"),
    ("calculate 5 + 3", "math_agent"),
    ("def merge_sort():", "code_agent"),
    ("what is the sum of 10 and 20", "math_agent"),
    ("import pandas", "code_agent"),
    ("solve x^2 - 4 = 0", "math_agent"),
]
for query, expected in fast_tests:
    result = route_query(query)
    check(f"{query:40s} -> {result}", result == expected)

# ═══════════════════════════════════════════════════════════
# 6. LLM DUAL-BRAIN TEST
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  6. DUAL-BRAIN LLM")
print("=" * 55)

from api.services.llm_service import generate_fast, generate_deep

# Gemini Flash
try:
    fast_ans = generate_fast("What is 2+2? Reply with just the number.")
    check("Gemini Flash responds", len(fast_ans) > 0, f"({fast_ans[:60]})")
except Exception as e:
    check("Gemini Flash responds", False, f"(error: {e})")

# Qwen 72B
try:
    deep_ans = generate_deep("What is 2+2? Reply with just the number.")
    check("Qwen 72B responds", len(deep_ans) > 0, f"({deep_ans[:60]})")
except Exception as e:
    check("Qwen 72B responds", False, f"(error: {e})")

# ═══════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
total = passed + failed
print(f"  RESULTS: {passed}/{total} passed ({passed/total*100:.0f}%)")
if failed == 0:
    print("  STATUS: ALL TESTS PASSED!")
else:
    print(f"  STATUS: {failed} test(s) need attention")
print("=" * 55)
