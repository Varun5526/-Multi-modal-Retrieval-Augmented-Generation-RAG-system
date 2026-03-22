import logging
from rag_engine.retrieval import vector_search
from api.services.llm_service import generate_response

logger = logging.getLogger(__name__)


def run(question: str, history: list = None) -> str:
    """Code agent: generates code-focused answers using context."""
    docs = vector_search(question)

    history_text = ""
    if history:
        recent = history[-5:]
        history_text = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in recent])
        history_text = f"Conversation:\n{history_text}\n\n"

    if docs:
        context = "\n\n".join([doc.get("content", "") for doc in docs])
        context_instruction = "Use the provided context to inform your code. Reference it where applicable."
    else:
        context = ""
        context_instruction = "No relevant context was found in the knowledge base. Use your general programming knowledge."
        logger.info("[CodeAgent] No context found, using general knowledge")

    prompt = f"""{history_text}You are an expert programmer.

{context_instruction}

{"Context:" + chr(10) + context + chr(10) + chr(10) if context else ""}Question: {question}

Provide:
1. Clear, correct, well-commented code in a code block with language specification
2. A brief explanation of how it works
3. Example usage if applicable

Code Solution:"""

    answer = generate_response(prompt, use_llama=True)
    return answer
