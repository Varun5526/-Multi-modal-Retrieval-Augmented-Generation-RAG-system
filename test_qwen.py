import os
import time
from huggingface_hub import InferenceClient

key = os.environ.get("HUGGINGFACE_API_KEY")
client = InferenceClient(api_key=key)

print("Calling Qwen-72B...")
start = time.time()
try:
    response = client.chat_completion(
        model="Qwen/Qwen2.5-72B-Instruct",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=10
    )
    print(response.choices[0].message.content)
except Exception as e:
    print(f"Error: {e}")
print(f"Time: {time.time()-start:.2f}s")
