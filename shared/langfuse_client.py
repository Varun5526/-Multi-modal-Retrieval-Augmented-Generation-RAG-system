"""
Langfuse observability client: singleton client with trace/span/generation helpers.
Auto-disabled if Langfuse is not configured.
"""
import os
import logging
from contextlib import contextmanager

logger = logging.getLogger(__name__)

_langfuse = None
_initialized = False
_enabled = False


def _ensure_initialized():
    global _langfuse, _initialized, _enabled
    if _initialized:
        return
    _initialized = True

    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    host = os.getenv("LANGFUSE_HOST", "http://localhost:3333")

    if not public_key or not secret_key:
        logger.info("[Langfuse] Not configured (missing keys), observability disabled")
        return

    try:
        from langfuse import Langfuse
        _langfuse = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            host=host,
        )
        _enabled = True
        logger.info(f"[Langfuse] Connected to {host}")
    except ImportError:
        logger.warning("[Langfuse] langfuse package not installed")
    except Exception as e:
        logger.warning(f"[Langfuse] Failed to initialize: {e}")


def is_enabled() -> bool:
    _ensure_initialized()
    return _enabled


def create_trace(name: str, metadata: dict = None, **kwargs):
    """Create a new Langfuse trace. Returns trace object or None."""
    _ensure_initialized()
    if not _enabled:
        return None
    try:
        return _langfuse.trace(name=name, metadata=metadata or {}, **kwargs)
    except Exception as e:
        logger.debug(f"[Langfuse] Failed to create trace: {e}")
        return None


def create_span(trace, name: str, **kwargs):
    """Create a span within a trace."""
    if trace is None:
        return None
    try:
        return trace.span(name=name, **kwargs)
    except Exception:
        return None


def create_generation(trace, name: str, model: str = None, input_text: str = None, output_text: str = None, **kwargs):
    """Log an LLM generation within a trace."""
    if trace is None:
        return None
    try:
        return trace.generation(
            name=name,
            model=model,
            input=input_text,
            output=output_text,
            **kwargs
        )
    except Exception:
        return None


def end_span(span, **kwargs):
    """End a span."""
    if span is None:
        return
    try:
        span.end(**kwargs)
    except Exception:
        pass


def flush():
    """Flush pending events to Langfuse."""
    _ensure_initialized()
    if _enabled and _langfuse:
        try:
            _langfuse.flush()
        except Exception:
            pass


@contextmanager
def trace_context(name: str, metadata: dict = None):
    """Context manager for tracing a block of code."""
    trace = create_trace(name, metadata=metadata)
    try:
        yield trace
    finally:
        flush()
