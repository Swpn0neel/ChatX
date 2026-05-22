import os
import time
from functools import wraps
from dotenv import load_dotenv

load_dotenv()

_pub = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip('"').strip("'")
_sec = os.environ.get("LANGFUSE_SECRET_KEY", "").strip('"').strip("'")
_host = os.environ.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com").strip('"').strip("'")

_ENABLED = _pub.startswith("pk-lf-") and _sec.startswith("sk-lf-")

if _ENABLED:
    from langfuse import Langfuse
    _langfuse = Langfuse(public_key=_pub, secret_key=_sec, host=_host)
    print(f"[observability] Langfuse tracing enabled → {_host}")
else:
    _langfuse = None


def trace_chat(model_name: str):
    """
    Decorator for assistant .chat() methods.
    Logs input, output, latency, and model name to Langfuse.
    No-op when Langfuse keys are not configured.
    Streaming responses are passed through untouched (tracing skipped for streams).
    """
    def decorator(chat_fn):
        @wraps(chat_fn)
        def wrapper(self, messages, **kwargs):
            # Skip tracing for streaming calls — buffering would break the UX
            if kwargs.get("stream", False) or not _ENABLED:
                return chat_fn(self, messages, **kwargs)

            trace = _langfuse.trace(name=f"{model_name}-chat")
            span = trace.span(name="generation", input={"messages": messages})
            start = time.time()
            try:
                result = chat_fn(self, messages, **kwargs)
                span.end(
                    output={"response": result if isinstance(result, str) else str(result)},
                    metadata={
                        "latency_ms": int((time.time() - start) * 1000),
                        "model": model_name,
                    },
                )
                return result
            except Exception as e:
                span.end(output={"error": str(e)}, level="ERROR")
                raise
        return wrapper
    return decorator
