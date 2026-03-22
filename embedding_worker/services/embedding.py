import os
import logging
import google.generativeai as genai

logger = logging.getLogger(__name__)

# Configure Gemini API
_configured = False

# Multimodal embedding model — supports text, images, video, audio, PDFs
MODEL_NAME = "models/gemini-embedding-2-preview"
EMBEDDING_DIM = 3072


def _ensure_configured():
    global _configured
    if not _configured:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is not set")
        genai.configure(api_key=api_key)
        _configured = True
        logger.info(f"[Embedding] Configured Gemini API with {MODEL_NAME} ({EMBEDDING_DIM}-dim)")


def generate_embedding(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
    """Convert text into a 3072-dim vector embedding using Gemini Embedding 2."""
    _ensure_configured()
    result = genai.embed_content(
        model=MODEL_NAME,
        content=text,
        task_type=task_type,
        output_dimensionality=EMBEDDING_DIM,
    )
    return result["embedding"]


def generate_query_embedding(text: str) -> list[float]:
    """Generate embedding for search queries (asymmetric retrieval)."""
    return generate_embedding(text, task_type="RETRIEVAL_QUERY")


def generate_embeddings_batch(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Batch-encode multiple texts at once for higher throughput."""
    _ensure_configured()
    result = genai.embed_content(
        model=MODEL_NAME,
        content=texts,
        task_type=task_type,
        output_dimensionality=EMBEDDING_DIM,
    )
    return result["embedding"]


def generate_image_embedding(image_bytes: bytes, mime_type: str = "image/png") -> list[float]:
    """
    Generate embedding directly from raw image bytes using Gemini Embedding 2.
    No need to describe the image first — true multimodal embedding.
    """
    _ensure_configured()
    result = genai.embed_content(
        model=MODEL_NAME,
        content={"mime_type": mime_type, "data": image_bytes},
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=EMBEDDING_DIM,
    )
    return result["embedding"]


def generate_video_embedding(video_bytes: bytes, mime_type: str = "video/mp4") -> list[float]:
    """
    Generate embedding directly from video bytes using Gemini Embedding 2.
    Supports up to 120 seconds of video.
    """
    _ensure_configured()
    result = genai.embed_content(
        model=MODEL_NAME,
        content={"mime_type": mime_type, "data": video_bytes},
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=EMBEDDING_DIM,
    )
    return result["embedding"]
