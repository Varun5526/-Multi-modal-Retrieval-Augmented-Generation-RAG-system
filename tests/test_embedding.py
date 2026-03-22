import sys
import os

# Add the project root to the path so we can import embedding_worker
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from embedding_worker.services.embedding import generate_embedding

text = "MongoDB Atlas provides vector search capabilities."

vector = generate_embedding(text)

print("Embedding length:", len(vector))
print("First 10 values:", vector[:10])