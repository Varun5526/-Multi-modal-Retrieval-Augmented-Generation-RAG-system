import logging
from rag_engine.hybrid_search import hybrid_search
from rag_engine.retrieval_grader import retrieve_with_correction
from rag_engine.prompt_builder import build_prompt, build_refine_prompt
from api.services.llm_service import generate_response
from shared.cag_cache import update_cache

logger = logging.getLogger(__name__)


def run(question: str, history: list = None, cached_docs: list = None) -> dict:
    """
    CRAG-enhanced retrieval agent.
    1. Retrieve (use CAG cache if available, otherwise CRAG loop)
    2. Draft answer (Mistral-7B)
    3. Verify & refine (Llama-3-8B) — skip if high confidence
    """
    # 1. Retrieval (use cache if available, otherwise CRAG corrective loop)
    metrics = {"vector_hits": 0, "bm25_hits": 0, "rerank_hits": 0}
    
    if cached_docs:
        docs = cached_docs
        grade = {"score": 8, "is_sufficient": True}
        logger.info(f"[RetrievalAgent] Using {len(docs)} cached docs (CAG)")
        metrics["rerank_hits"] = len(docs)
    else:
        docs, grade, metrics = retrieve_with_correction(question, hybrid_search, max_attempts=3)
        # Cache the results for future queries
        if docs:
            update_cache(question, docs)

    if not docs:
        logger.info("[RetrievalAgent] No relevant documents found. Responding with general LLM knowledge.")
        # Build a prompt for general chat when no context is found
        chat_prompt = f"""The following is a friendly chat between a human and an AI.
The AI is helpful, polite, and can answer general questions even if it doesn't have specific documents in its knowledge base.
If the user asks a question about a specific topic and you don't have documents for it, provide a helpful answer from your general knowledge but mention that you didn't find specific documents in the knowledge base.

Conversation History:
{history if history else "No previous conversation."}

User: {question}
AI:"""
        answer = generate_response(chat_prompt, use_llama=True)  # Use Qwen 72B for general chat for best quality
        return {"answer": answer, "metrics": metrics}


    # Determine confidence from CRAG grade
    high_confidence = grade.get("score", 0) >= 8 and len(docs) >= 3

    # 2. Mistral Draft
    draft_prompt = build_prompt(question, docs, history=history)
    draft_answer = generate_response(draft_prompt, use_llama=False)

    # 3. Skip verification if high confidence and substantial draft
    if high_confidence and len(draft_answer.strip()) > 80:
        logger.info(f"[RetrievalAgent] High confidence (CRAG score={grade.get('score')}), skipping verification")
        return {"answer": draft_answer, "metrics": metrics}

    # 4. Llama Verify & Refine
    if len(draft_answer.strip()) < 30:
        # Draft too short — let Llama handle from scratch
        final_prompt = build_prompt(question, docs, history=history)
        final_answer = generate_response(final_prompt, use_llama=True)
    else:
        refine_prompt = build_refine_prompt(question, docs, draft_answer)
        final_answer = generate_response(refine_prompt, use_llama=True)

    return {"answer": final_answer, "metrics": metrics}


