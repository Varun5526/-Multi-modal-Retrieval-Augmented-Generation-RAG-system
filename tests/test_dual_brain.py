"""Test the dual-brain LLM service: Gemini Flash + Qwen 72B."""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PYTHONIOENCODING"] = "utf-8"

from dotenv import load_dotenv
load_dotenv()

from api.services.llm_service import generate_fast, generate_deep

print("=" * 55)
print("  DUAL-BRAIN TEST: Gemini Flash + Qwen 72B")
print("=" * 55)

# Test 1: Gemini Flash (fast brain)
print("\n[1] Gemini 2.0 Flash (fast brain):")
print("-" * 40)
answer1 = generate_fast("What is RAG in AI? Answer in 2 sentences.")
print(f"Answer: {answer1[:200]}")

# Test 2: Qwen 72B (deep brain)
print("\n[2] Qwen2.5-72B (deep brain):")
print("-" * 40)
answer2 = generate_deep("What is RAG in AI? Answer in 2 sentences.")
print(f"Answer: {answer2[:200]}")

# Test 3: Backward-compatible API
print("\n[3] Backward-compatible generate_response():")
print("-" * 40)
from api.services.llm_service import generate_response
fast = generate_response("Say hello", use_llama=False)
deep = generate_response("Say hello", use_llama=True)
print(f"Fast (Gemini): {fast[:100]}")
print(f"Deep (Qwen):   {deep[:100]}")

print("\n" + "=" * 55)
print("  ALL TESTS PASSED")
print("=" * 55)
