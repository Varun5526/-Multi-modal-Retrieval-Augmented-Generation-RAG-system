import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_engine.retrieval import vector_search

query = "What is vector search?"

results = vector_search(query, top_k=3)

print(f"Query: {query}")
print("\nTop 3 results:")
for i, doc in enumerate(results):
    print(f"\n{i+1}. Score: {doc.get('score')}")
    print(f"   Content: {doc.get('content')}")