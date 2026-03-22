import logging
from rag_engine.retrieval import vector_search
from api.services.llm_service import generate_response

logger = logging.getLogger(__name__)


def run(question: str, history: list = None) -> str:
    """
    Math agent: handles calculation and math-related queries.
    Optionally retrieves context for domain-specific math questions.
    Uses Llama for stronger reasoning capabilities.
    """
    # Optional retrieval for domain-specific math
    docs = vector_search(question, top_k=3)
    context_text = ""
    if docs:
        context = "\n\n".join([doc.get("content", "") for doc in docs])
        context_text = f"Relevant Data:\n{context}\n\n"
        logger.info(f"[MathAgent] Found {len(docs)} relevant context chunks")

    history_text = ""
    if history:
        recent = history[-3:]  # Bounded history for math
        history_text = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in recent])
        history_text = f"Recent Conversation:\n{history_text}\n\n"

    prompt = f"""{history_text}{context_text}You are an expert mathematician and calculation assistant.

Solve the following problem step by step:
1. State the formula or approach
2. Show each calculation step clearly
3. State the final answer

Question: {question}

Step-by-step solution:"""

    answer = generate_response(prompt, use_llama=True)
    return answer
