import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.mongo_client import collection
from embedding_worker.services.embedding import generate_embedding

if collection is None:
    print("❌ Cannot proceed because collection is None.")
    sys.exit(1)

text = "MongoDB Atlas supports vector search for AI applications."

print(f"Generating embedding for text: '{text}'...")
vector = generate_embedding(text)

doc = {
    "content": text,
    "embedding": vector,
    "source": "test_doc"
}

print("Inserting document into MongoDB...")
collection.insert_one(doc)

print("✅ Document inserted successfully!")