from sentence_transformers import CrossEncoder
import time

print("Loading CrossEncoder...")
start = time.time()
try:
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)
    print(f"Loaded in {time.time()-start:.2f}s")
    
    start2 = time.time()
    score = model.predict([("How are you?", "I am fine")])
    print(f"Scored in {time.time()-start2:.2f}s, score: {score}")
except Exception as e:
    print(f"Error: {e}")
