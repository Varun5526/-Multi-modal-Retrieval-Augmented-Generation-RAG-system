import logging
from api.services.llm_service import generate_response

logger = logging.getLogger(__name__)


def combine(question: str, agent_name: str, agent_output: str) -> str:
    """
    Answer agent: takes the output from a specialized agent and
    polishes it into a final, coherent response.
    Skips formatting if output is already well-structured.
    """
    # Skip formatting if output is already well-structured
    if _is_well_formatted(agent_output):
        logger.info(f"[AnswerAgent] Output from {agent_name} is well-formatted, skipping polish")
        return agent_output

    prompt = f"""You are a final answer formatter. You received output from the "{agent_name}" specialist.

Your job is to present this information as a clear, well-structured, and helpful response to the user.
Do NOT add information that wasn't in the specialist's output.
Preserve code blocks and mathematical notation exactly as-is.
Improve readability and formatting only.

User Question: {question}

Specialist Output:
{agent_output}

Final Response:"""

    final = generate_response(prompt, use_llama=False)
    return final


def _is_well_formatted(text: str) -> bool:
    """Heuristic: consider output well-formatted if it has code blocks or numbered steps."""
    has_code_block = "```" in text
    has_steps = any(text.strip().startswith(f"{i}.") or f"\n{i}." in text for i in range(1, 6))
    is_long_enough = len(text.strip()) > 100
    return is_long_enough and (has_code_block or has_steps)
