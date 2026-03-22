def build_prompt(question: str, documents: list, history: list = None) -> str:
    """
    Build a grounded RAG prompt with retrieved context, citation support,
    and token-aware conversation history.
    """
    context_parts = []
    for i, doc in enumerate(documents):
        score = doc.get('score')
        page = doc.get('page_number')
        
        score_str = f", relevance={score:.3f}" if isinstance(score, (int, float)) else ""
        page_str = f", Page {page}" if page else ""
        
        content = doc.get('content', '')
        context_parts.append(f"[Source {i+1}{score_str}{page_str}]\n{content}")
    context = "\n\n---\n\n".join(context_parts)

    history_text = ""
    if history:
        recent = history[-5:]
        # Token-aware truncation: ~2000 chars budget for history
        history_entries = []
        char_budget = 2000
        for msg in reversed(recent):
            entry = f"{msg['role'].capitalize()}: {msg['content']}"
            if char_budget - len(entry) < 0:
                break
            history_entries.insert(0, entry)
            char_budget -= len(entry)
        if history_entries:
            history_text = "Conversation History:\n" + "\n".join(history_entries) + "\n\n"

    prompt = f"""{history_text}You are a precise AI assistant. Answer the question using ONLY the provided context below.
Cite sources as [Source N] when making claims based on specific chunks.
If the context does not contain enough information, say "I don't have enough information to answer this accurately."
Do NOT make up facts. Be concise and direct.

Context:
{context}

Question: {question}

Answer:"""
    return prompt


def build_refine_prompt(question: str, documents: list, draft_answer: str) -> str:
    """
    Build a verification prompt for the Llama model to cross-check the draft.
    """
    context_parts = []
    for i, doc in enumerate(documents):
        score = doc.get('score')
        page = doc.get('page_number')
        
        score_str = f", relevance={score:.3f}" if isinstance(score, (int, float)) else ""
        page_str = f", Page {page}" if page else ""
        
        content = doc.get('content', '')
        context_parts.append(f"[Source {i+1}{score_str}{page_str}]\n{content}")
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a fact-checking AI. Your job is to verify and improve the Draft Answer.

Rules:
1. Every claim in the answer MUST be directly supported by the Context.
2. Remove any statement not supported by the Context.
3. Fix any inaccuracies.
4. Keep the answer concise and well-structured.
5. Preserve [Source N] citations where applicable.
6. Return ONLY the final refined answer text.

Context:
{context}

Question: {question}

Draft Answer:
{draft_answer}

Verified Answer:"""
    return prompt
