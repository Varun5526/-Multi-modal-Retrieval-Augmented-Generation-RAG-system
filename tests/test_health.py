"""Quick project health test — tests router, embedding, chunking, and MongoDB connection."""
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

passed = 0
failed = 0

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  ✅ {name} {detail}")
    else:
        failed += 1
        print(f"  ❌ {name} {detail}")

# ── 1. Router Tests ──────────────────────────────────────
print("\n🧠 Router (Gemini 2.0 Flash + keyword fast-path):")
from rag_engine.router import route_query

tests = [
    ("What is vector search?", "retrieval_agent"),
    ("write Python code for MongoDB", "code_agent"),
    ("calculate 15 * 7", "math_agent"),
    ("explain RAG architecture", "retrieval_agent"),
    ("show me a function to sort arrays", "code_agent"),
    ("what is the sum of 100 and 200", "math_agent"),
]
for query, expected in tests:
    result = route_query(query)
    check(f"{query[:45]:47s} → {result}", result == expected)

# ── 2. Embedding Tests ───────────────────────────────────
print("\n📐 Embedding (Gemini Embedding 2 Preview):")
from embedding_worker.services.embedding import generate_embedding, generate_query_embedding, generate_embeddings_batch

emb = generate_embedding("Test document about vector search")
check(f"Single embedding", len(emb) == 3072, f"(dim={len(emb)})")

q_emb = generate_query_embedding("What is vector search?")
check(f"Query embedding", len(q_emb) == 3072, f"(dim={len(q_emb)})")

batch = generate_embeddings_batch(["Hello world", "Testing batch"])
check(f"Batch embedding", len(batch) == 2 and len(batch[0]) == 3072, f"(count={len(batch)}, dim={len(batch[0])})")

# ── 3. Chunking Tests ────────────────────────────────────
print("\n✂️ Chunking (sentence-aware):")
from embedding_worker.services.chunking import chunk_text

text = "Vector search enables finding similar items. MongoDB Atlas supports native vector search with HNSW. This allows efficient nearest neighbor queries. RAG systems combine retrieval with generation."
chunks = chunk_text(text, chunk_size=150, chunk_overlap=30)
check(f"Chunking", len(chunks) >= 2, f"({len(chunks)} chunks from {len(text)} chars)")

empty = chunk_text("")
check(f"Empty text", len(empty) == 0)

# ── 4. MongoDB Connection ────────────────────────────────
print("\n🗄️ MongoDB Atlas:")
from shared.mongo_client import collection, history_collection

check(f"Documents collection", collection is not None)
check(f"History collection", history_collection is not None)

if collection is not None:
    count = collection.count_documents({})
    check(f"Document count", True, f"({count} documents)")

# ── 5. Web Scraper ────────────────────────────────────────
print("\n🌐 Web Scraper:")
import warnings
warnings.filterwarnings("ignore")
from ingestion.web_scraper import scrape_webpage
from ingestion.text_cleaner import clean_text

try:
    raw = scrape_webpage("https://httpbin.org/html")
    cleaned = clean_text(raw)
    check(f"Scrape + clean", len(cleaned) > 100, f"({len(cleaned)} chars)")
except Exception as e:
    check(f"Scrape + clean", False, f"(error: {e})")

# ── Summary ──────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"  Results: {passed} passed, {failed} failed")
print(f"{'='*50}")
