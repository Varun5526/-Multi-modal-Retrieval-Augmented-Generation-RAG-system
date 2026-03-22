import os
import json
import logging
import google.generativeai as genai

logger = logging.getLogger(__name__)

# Fast-path: definitive keywords that clearly indicate an agent
DEFINITE_CODE = [
    "write code", "code example", "show me the code", "implement a function",
    "def ", "print(", "class ", "import ", "write a script", "code snippet",
    "write a program", "give me the code",
]
DEFINITE_MATH = [
    "calculate", "compute", "solve", "integral of", "derivative of",
    "what is the sum of", "how much is", "multiply", "divide by",
    "percentage of", "equation",
]

VALID_CATEGORIES = {"retrieval", "code", "math", "general"}
CATEGORY_TO_AGENT = {
    "retrieval": "retrieval_agent",
    "code": "code_agent",
    "math": "math_agent",
    "general": "retrieval_agent",  # Use retrieval_agent but it will now handle general chat
}

# Singleton Gemini model for routing
_router_model = None


def _get_router_model():
    global _router_model
    if _router_model is None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is not set")
        genai.configure(api_key=api_key)
        _router_model = genai.GenerativeModel(
            "gemini-2.0-flash",
            generation_config=genai.GenerationConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        logger.info("[Router] Gemini-2.0-Flash router model initialized")
    return _router_model


def route_query(query: str) -> str:
    """
    Two-tier routing: fast keyword match for obvious cases, Gemini Flash for ambiguous.
    """
    query_lower = query.lower().strip()

    # Fast path for greetings
    greetings = ["hi", "hello", "hey", "how are you", "good morning", "good evening", "good afternoon"]
    if query_lower in greetings:
        logger.info(f"[Router] Fast-path: general_chat (matched greeting)")
        return "retrieval_agent"

    # Fast path for unambiguous queries
    for keyword in DEFINITE_CODE:
        if keyword in query_lower:
            logger.info(f"[Router] Fast-path: code_agent (matched '{keyword}')")
            return "code_agent"
    for keyword in DEFINITE_MATH:
        if keyword in query_lower:
            logger.info(f"[Router] Fast-path: math_agent (matched '{keyword}')")
            return "math_agent"

    # Gemini Flash classification for ambiguous queries (with Qwen fallback)
    try:
        from api.services.llm_service import generate_fast
        
        prompt = f"""Classify this query into one: retrieval, code, math, general.
Return ONLY JSON: {{"category": "<category>", "confidence": <0.0-1.0>}}

Query: {query}"""

        response_text = generate_fast(prompt, system_prompt="You are a classifier.")
        
        # Strip potential markdown formatting if returned
        if "```json" in response_text:
            response_text = response_text.split("```json")[-1].split("```")[0]
            
        result = json.loads(response_text)
        category = result.get("category", "retrieval").lower().strip()
        confidence = result.get("confidence", 0.0)

        if category not in VALID_CATEGORIES:
            category = "retrieval"

        agent = CATEGORY_TO_AGENT[category]
        logger.info(f"[Router] AI-routed ({agent}) (category={category}, confidence={confidence:.2f})")
        return agent

    except Exception as e:
        logger.warning(f"[Router] Gemini classification failed: {e}, defaulting to retrieval_agent")

    return "retrieval_agent"

