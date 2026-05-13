import uuid
import logging
import time
from rag_engine.router import route_query
from rag_engine.agents import retrieval_agent, code_agent, math_agent, answer_agent
from shared.chat_memory import save_chat, get_chat_history
from shared.cag_cache import get_cached_context, update_cache
from shared.langfuse_client import trace_context, create_span, end_span, create_generation

logger = logging.getLogger(__name__)


def handle_query(question: str, session_id: str = "default_session") -> dict:
    """
    Multi-agent RAG orchestrator with CAG cache, Langfuse tracing, and error handling.
    """
    request_id = uuid.uuid4().hex[:8]
    start = time.time()
    cache_hit = False
    # Initialize here to prevent UnboundLocalError in code/math agent paths
    metrics = {}
    sources = []

    logger.info(f"[RAG:{request_id}] New query: {question[:80]}...")

    with trace_context("rag_query", metadata={"request_id": request_id, "session_id": session_id}) as trace:

        # 0. Fetch Conversation History (Increased to 50 for broader context)
        history = get_chat_history(session_id, limit=50)

        # 0.5 Check CAG cache for retrieval queries
        cache_span = create_span(trace, "cag_cache_check")
        cached_docs = get_cached_context(question)
        if cached_docs:
            cache_hit = True
            logger.info(f"[RAG:{request_id}] CAG cache hit ({len(cached_docs)} docs)")
        end_span(cache_span, output={"cache_hit": cache_hit, "cached_docs_count": len(cached_docs) if cached_docs else 0})

        # 1. Route query
        route_span = create_span(trace, "route_query")
        agent_name = route_query(question)
        end_span(route_span, output={"agent": agent_name})
        logger.info(f"[RAG:{request_id}] Routed to {agent_name}")

        # 2. Dispatch to agent with error handling
        agent_span = create_span(trace, f"agent_{agent_name}")
        try:
            if agent_name == "code_agent":
                agent_output = code_agent.run(question, history=history)
                final_answer = answer_agent.combine(question, agent_name, agent_output)
            elif agent_name == "math_agent":
                agent_output = math_agent.run(question, history=history)
                final_answer = answer_agent.combine(question, agent_name, agent_output)
            else:
                agent_res = retrieval_agent.run(question, history=history, cached_docs=cached_docs)
                if isinstance(agent_res, dict):
                    final_answer = agent_res.get("answer", "")
                    metrics = agent_res.get("metrics", {})
                    # Extract source names for frontend Source Chips
                    sources = list({
                        doc.get("source", "document")
                        for doc in agent_res.get("docs", [])
                        if doc.get("source")
                    })
                else:
                    final_answer = agent_res

            end_span(agent_span, output={"answer_length": len(final_answer)})

        except Exception as e:
            logger.error(f"[RAG:{request_id}] Agent {agent_name} failed: {e}", exc_info=True)
            final_answer = "I encountered an error processing your request. Please try again."
            end_span(agent_span, output={"error": str(e)})

        # Log final generation
        create_generation(trace, "final_answer", input_text=question, output_text=final_answer[:500])

        # 4. Save to history
        try:
            save_chat(session_id, question, final_answer)
        except Exception as e:
            logger.warning(f"[RAG:{request_id}] Failed to save history: {e}")

    elapsed = time.time() - start
    logger.info(f"[RAG:{request_id}] Completed in {elapsed:.2f}s | Agent: {agent_name} | Cache: {'HIT' if cache_hit else 'MISS'}")

    return {
        "answer": final_answer,
        "agent": agent_name,
        "request_id": request_id,
        "latency_ms": round(elapsed * 1000),
        "cache_hit": cache_hit,
        "sources": sources,
        "metrics": metrics,
    }


