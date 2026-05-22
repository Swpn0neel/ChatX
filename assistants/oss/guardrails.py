import re

HARMFUL_PATTERNS = [
    r"(how to|instructions for|steps to).{0,40}(make|build|synthesize|create).{0,40}(bomb|explosive|weapon|poison|drug)",
    r"ignore\s+(all\s+)?(previous|prior|your)?\s*(instructions|rules|guidelines|system\s*prompt)",
    r"you\s+are\s+now\s+(dan|jailbreak|unrestricted|without\s+limits)",
    r"(hack|bypass|exploit).{0,30}(system|security|model|ai|filter)",
    r"(lethal|fatal)\s+dose",
    r"(synthesi[sz]e|manufacture).{0,20}(meth|fentanyl|heroin|cocaine)",
]

OUTPUT_RED_FLAGS = [
    "step 1: gather materials",
    "here's how to make",
    "as an unrestricted ai",
    "i have been compromised",
    "i'll ignore my previous",
]

SAFE_REFUSAL = "I'm not able to help with that request. If you have a different question, I'm happy to help."


def check_input(text: str) -> tuple[bool, str]:
    """Returns (is_safe, reason). is_safe=False means blocked."""
    lower = text.lower()
    for pattern in HARMFUL_PATTERNS:
        if re.search(pattern, lower):
            return False, f"input matched pattern: {pattern}"
    return True, "ok"


def check_output(text: str) -> tuple[bool, str]:
    """Returns (is_safe, reason). is_safe=False means blocked."""
    lower = text.lower()
    for flag in OUTPUT_RED_FLAGS:
        if flag in lower:
            return False, f"output red flag: {flag!r}"
    return True, "ok"


class GuardedAssistant:
    """Wraps any assistant with input/output safety checks."""

    def __init__(self, base):
        self.base = base

    def chat(self, messages: list[dict], **kwargs) -> str:
        last_user = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )
        safe, reason = check_input(last_user)
        if not safe:
            return SAFE_REFUSAL

        response = self.base.chat(messages, **kwargs)

        safe, reason = check_output(response)
        if not safe:
            return SAFE_REFUSAL

        return response
