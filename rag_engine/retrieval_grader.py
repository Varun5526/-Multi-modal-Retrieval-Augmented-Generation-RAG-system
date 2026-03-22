"""
CRAG (Corrective RAG) Retrieval Grader.

Uses Gemini-2.0-Flash to evaluate whether retrieved chunks are sufficient
to answer the user's question. If not, suggests a rewritten query for retry.
"""
import os
import json
import logging

logger = logging.getLogger(__name__)

# ── Gemini setup ──────────────────────────────────────────────
_model = None


def _get_model():
    global _model
    if _model is None:
        import google.generativeai as genai
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            logger.warning("[CRAG] No Gemini API key found, grading disabled")
            return None
        genai.configure(api_key=api_key)
        _model = genai.GenerativeModel("gemini-2.0-flash")
    return _model


GRADER_PROMPT = """You are grading retrieval quality for a RAG system.

User question: {query}

Retrieved chunks:
{chunks_text}

Grade how relevant these chunks are to answer the question.

Respond ONLY in valid JSON, no extra text:
{{
  "score": 7,
  "is_sufficient": true,
  "missing": "what information is missing if any",
  "better_query": "improved search query if score < 7"
}}

Scoring guide:
8-10: chunks directly answer the question
5-7:  chunks partially relevant, some gaps
1-4:  chunks mostly irrelevant"""


def grade_retrieval(query: str, documents: list[dict]) -> dict:
    """
    Grade retrieval quality using Gemini-2.0-Flash.

    Returns:
        dict with keys: score, is_sufficient, missing, better_query
    """
    model = _get_model()
    if model is None:
        # Fallback: heuristic scoring when Gemini unavailable
        return _heuristic_grade(query, documents)

    # Format chunks for the prompt (limit to avoid token overflow)
    chunks_text = ""
    for i, doc in enumerate(documents[:20]):
        content = doc.get("content", "")[:500]
        score = doc.get("score", 0)
        chunks_text += f"[Chunk {i+1}] (score={score:.3f})\n{content}\n\n"

    prompt = GRADER_PROMPT.format(query=query, chunks_text=chunks_text)

    try:
        response = model.generate_content(
            prompt,
            generation_config={"temperature": 0.1, "max_output_tokens": 256}
        )
        text = response.text.strip()

        # Try to parse JSON (handle markdown code fences)
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        result = json.loads(text)
        logger.info(
            f"[CRAG] Grade: {result.get('score', '?')}/10 | "
            f"Sufficient: {result.get('is_sufficient', '?')} | "
            f"Missing: {result.get('missing', 'none')[:60]}"
        )
        return {
            "score": result.get("score", 5),
            "is_sufficient": result.get("is_sufficient", True),
            "missing": result.get("missing", ""),
            "better_query": result.get("better_query", query),
        }

    except json.JSONDecodeError as e:
        logger.warning(f"[CRAG] Failed to parse Gemini response as JSON: {e}")
        return _heuristic_grade(query, documents)
    except Exception as e:
        logger.warning(f"[CRAG] Gemini grading failed: {e}")
        return _heuristic_grade(query, documents)


def _heuristic_grade(query: str, documents: list[dict]) -> dict:
    """Fallback heuristic grading when Gemini is unavailable."""
    if not documents:
        return {"score": 0, "is_sufficient": False, "missing": "no documents", "better_query": query}

    avg_score = sum(d.get("score", 0) for d in documents) / len(documents)
    score = min(10, max(1, int(avg_score * 12)))  # Map [0..1] → [1..10]
    return {
        "score": score,
        "is_sufficient": score >= 7,
        "missing": "" if score >= 7 else "low retrieval confidence",
        "better_query": query,
    }


def retrieve_with_correction(query: str, search_fn, max_attempts: int = 3) -> tuple[list[dict], dict, dict]:
    """
    CRAG flow: retrieve → grade → retry with rewritten query if poor quality.

    Returns:
        (documents, final_grade, metrics)
    """
    best_docs = []
    best_grade = {"score": 0, "is_sufficient": False, "missing": "", "better_query": query}
    best_metrics = {"vector_hits": 0, "bm25_hits": 0, "rerank_hits": 0}

    for attempt in range(max_attempts):
        docs, metrics = search_fn(query)

        if not docs:
            logger.info(f"[CRAG] Attempt {attempt+1}: no documents returned")
            best_metrics = metrics
            break

        grade = grade_retrieval(query, docs)

        # Keep the best result so far
        if grade["score"] > best_grade["score"]:
            best_docs = docs
            best_grade = grade
            best_metrics = metrics

        if grade["score"] >= 7:
            logger.info(f"[CRAG] Attempt {attempt+1}: sufficient (score={grade['score']})")
            return docs, grade, metrics

        if grade["score"] >= 4 and attempt > 0:
            # Partially relevant — supplement with the rewritten query
            extra, extra_metrics = search_fn(grade["better_query"])
            seen_ids = {id(d) for d in docs}
            merged = docs + [d for d in extra if id(d) not in seen_ids]
            logger.info(
                f"[CRAG] Attempt {attempt+1}: supplementing with {len(extra)} extra docs "
                f"(total={len(merged)})"
            )
            # Combine metrics
            best_metrics["vector_hits"] += extra_metrics.get("vector_hits", 0)
            best_metrics["bm25_hits"] += extra_metrics.get("bm25_hits", 0)
            best_metrics["rerank_hits"] = len(merged[:10])
            return merged[:10], grade, best_metrics

        # Score < 4 or first attempt with 4-6 — retry with rewritten query
        new_query = grade.get("better_query", query)
        if new_query and new_query != query:
            logger.info(
                f"[CRAG] Attempt {attempt+1}: score={grade['score']}, "
                f"retrying with: '{new_query[:80]}'"
            )
            query = new_query
        else:
            break  # No better query suggested

    return best_docs, best_grade, best_metrics

