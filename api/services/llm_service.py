"""
Dual-Brain LLM Service
  • FAST brain: Gemini 2.0 Flash (drafting, quick answers)
  • DEEP brain: Qwen2.5-72B-Instruct (verification, complex reasoning)
"""
import os
import re
import time
import hashlib
import logging
from collections import OrderedDict
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ── Configuration ───────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
HF_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "dummy_key")

QWEN_MODEL = "Qwen/Qwen2.5-72B-Instruct"

# ── Bounded in-memory response cache ──────────────────────────
MAX_CACHE_SIZE = 200
_response_cache: OrderedDict[str, tuple[str, float]] = OrderedDict()
CACHE_TTL = 300  # 5-minute TTL

# ── Gemini circuit-breaker ─────────────────────────────────────
# When Gemini hits a long rate-limit, we skip it entirely until cooldown expires
_gemini_cooldown_until: float = 0.0  # epoch seconds

# ── Initialize clients ──────────────────────────────────────────
import google.generativeai as genai
genai.configure(api_key=GEMINI_API_KEY)

_gemini_model = genai.GenerativeModel(
    "gemini-2.0-flash",
    generation_config=genai.GenerationConfig(
        temperature=0.1,
        max_output_tokens=1024,
        top_p=0.9,
    ),
)

from huggingface_hub import InferenceClient

def _get_hf_client() -> InferenceClient:
    """Return HF client with the latest API key from env (supports hot key swap)."""
    key = os.getenv("HUGGINGFACE_API_KEY", HF_API_KEY)
    return InferenceClient(api_key=key)

logger.info("[LLM] Dual-brain initialized: Gemini Flash (fast) + Qwen 72B (deep)")


def _cache_get(key: str) -> str | None:
    """Check cache and return value if fresh."""
    if key in _response_cache:
        text, ts = _response_cache[key]
        if time.time() - ts < CACHE_TTL:
            return text
    return None


def _cache_set(key: str, value: str):
    """Store in bounded LRU cache."""
    _response_cache[key] = (value, time.time())
    if len(_response_cache) > MAX_CACHE_SIZE:
        _response_cache.popitem(last=False)


def generate_fast(prompt: str, system_prompt: str = "You are a precise AI assistant. Be concise and grounded.", max_retries: int = 2, _skip_fallback: bool = False) -> str:
    """
    FAST brain: Gemini 2.0 Flash
    Use for: drafting, routing, quick answers, code generation.
    """
    global _gemini_cooldown_until
    RATE_LIMIT_MSG = "I'm currently experiencing high demand on both AI engines. Please try again in a few minutes."

    cache_key = f"gemini:{hashlib.sha256(prompt.encode()).hexdigest()[:16]}"
    cached = _cache_get(cache_key)
    if cached:
        logger.info("[LLM] Cache hit (Gemini Flash)")
        return cached

    # Circuit-breaker: skip Gemini entirely if it's in a known cooldown window
    if time.time() < _gemini_cooldown_until:
        remaining = int(_gemini_cooldown_until - time.time())
        logger.warning(f"[LLM] Gemini circuit-breaker OPEN (cooldown {remaining}s left), routing directly to Qwen")
        if _skip_fallback:
            return RATE_LIMIT_MSG
        return generate_deep(prompt, system_prompt, _skip_fallback=True)

    for attempt in range(max_retries + 1):
        try:
            start = time.time()
            response = _gemini_model.generate_content(
                f"[System: {system_prompt}]\n\n{prompt}"
            )
            # Success — reset circuit-breaker
            _gemini_cooldown_until = 0.0
            elapsed = time.time() - start
            result = response.text.strip()
            logger.info(f"[LLM] Gemini Flash responded in {elapsed:.2f}s ({len(result)} chars)")
            _cache_set(cache_key, result)
            return result
        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "quota" in error_str.lower():
                # Parse retry-after from error message (e.g. "retry in 58.9s")
                match = re.search(r"retry[^\d]+(\d+\.?\d*)", error_str, re.IGNORECASE)
                retry_after = float(match.group(1)) if match else 60.0
                if retry_after > 10:
                    # Long cooldown — open circuit-breaker and jump to Qwen immediately
                    _gemini_cooldown_until = time.time() + retry_after
                    logger.warning(f"[LLM] Gemini rate limit: {retry_after:.0f}s cooldown. Circuit-breaker OPEN, routing to Qwen.")
                    if _skip_fallback:
                        return RATE_LIMIT_MSG
                    try:
                        return generate_deep(prompt, system_prompt, _skip_fallback=True)
                    except Exception as e2:
                        return RATE_LIMIT_MSG
                wait_time = (2 ** attempt) + (0.1 * attempt)
                logger.warning(f"[LLM] Gemini 429. Retrying in {wait_time:.1f}s... (Attempt {attempt+1}/{max_retries+1})")
                time.sleep(wait_time)
                continue
            logger.warning(f"[LLM] Gemini attempt {attempt + 1} failed: {e}")
            if attempt == max_retries:
                if _skip_fallback:
                    return RATE_LIMIT_MSG
                logger.error("[LLM] Gemini Flash exhausted, falling back to Qwen 72B")
                try:
                    return generate_deep(prompt, system_prompt, _skip_fallback=True)
                except Exception as e2:
                    return RATE_LIMIT_MSG
            time.sleep(1)

    return RATE_LIMIT_MSG


def generate_deep(prompt: str, system_prompt: str = "You are a precise AI assistant. Verify facts carefully. Be thorough.", max_retries: int = 2, _skip_fallback: bool = False) -> str:
    """
    DEEP brain: Qwen2.5-72B-Instruct (via HuggingFace Inference API)
    Use for: verification, fact-checking, complex reasoning, final answers.
    """
    RATE_LIMIT_MSG = "I'm currently experiencing high demand on both AI engines. Please try again in a few minutes."

    cache_key = f"qwen72b:{hashlib.sha256(prompt.encode()).hexdigest()[:16]}"
    cached = _cache_get(cache_key)
    if cached:
        logger.info("[LLM] Cache hit (Qwen 72B)")
        return cached

    hf = _get_hf_client()  # always pick up the latest key from env

    for attempt in range(max_retries + 1):
        try:
            start = time.time()
            response = hf.chat_completion(
                model=QWEN_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=1024,
                top_p=0.9,
            )
            elapsed = time.time() - start
            result = response.choices[0].message.content.strip()
            logger.info(f"[LLM] Qwen 72B responded in {elapsed:.2f}s ({len(result)} chars)")
            _cache_set(cache_key, result)
            return result
        except Exception as e:
            error_str = str(e).lower()
            if "429" in error_str or "too many requests" in error_str:
                wait_time = (2 ** attempt) + 1
                logger.warning(f"[LLM] Qwen rate limit (429) hit. Retrying in {wait_time}s...")
                time.sleep(wait_time)
                continue
            logger.warning(f"[LLM] Qwen attempt {attempt + 1} failed: {e}")
            if attempt == max_retries:
                if _skip_fallback:
                    logger.critical("[LLM] Qwen exhausted (in fallback). Returning error message.")
                    return RATE_LIMIT_MSG
                logger.error("[LLM] Qwen 72B exhausted, falling back to Gemini Flash")
                return generate_fast(prompt, system_prompt, _skip_fallback=True)
            time.sleep(1)

    return RATE_LIMIT_MSG


# ── Backward-compatible wrapper ──────────────────────────────────
def generate_response(prompt: str, use_llama: bool = False, **kwargs) -> str:
    """
    Backward-compatible API.
    use_llama=False → Gemini Flash (fast draft)
    use_llama=True  → Qwen 72B (deep verification)
    """
    if use_llama:
        return generate_deep(prompt, **kwargs)
    else:
        return generate_fast(prompt, **kwargs)
