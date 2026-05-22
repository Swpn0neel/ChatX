import os
import time
from functools import wraps
from dotenv import load_dotenv

load_dotenv()

# Langfuse is optional — if keys aren't set, tracing is a no-op
_ENABLED = bool(
    os.environ.get("LANGFUSE_PUBLIC_KEY", "").startswith("lf_pk_") and
    not os.environ.get("LANGFUSE_PUBLIC_KEY", "").endswith("...")
)

if _ENABLED:
    from langfuse import Langfuse
    _langfuse = Langfuse(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
    )
else:
    _langfuse = None


def trace_chat(model_name: str):
    """
    Decorator for assistant .chat() methods.
    Logs input messages, output response, latency, and model name to Langfuse.
    Falls back to a no-op if Langfuse keys are not configured.
    """
    def decorator(chat_fn):
        @wraps(chat_fn)
        def wrapper(self, messages, **kwargs):
            if not _ENABLED:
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
