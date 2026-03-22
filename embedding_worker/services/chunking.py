import re


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    """
    Sentence-aware sliding window chunker.
    Tries to break at sentence boundaries for better semantic coherence.
    Increased overlap to 100 chars to preserve context across chunk boundaries.
    """
    # Clean the text first
    text = text.strip()
    if not text:
        return []

    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text)

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        # If adding this sentence exceeds chunk_size, save current and start new
        if len(current_chunk) + len(sentence) > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())

            # Keep overlap: take the last `chunk_overlap` chars of current chunk
            overlap_text = current_chunk[-chunk_overlap:] if len(current_chunk) > chunk_overlap else current_chunk
            current_chunk = overlap_text + " " + sentence
        else:
            current_chunk += (" " + sentence if current_chunk else sentence)

    # Don't forget the last chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    # Filter out chunks that are too small to be useful
    chunks = [c for c in chunks if len(c) > 20]

    return chunks