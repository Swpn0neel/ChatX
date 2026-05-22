from dataclasses import dataclass, field

SYSTEM_PROMPT = (
    "You are a helpful, honest personal assistant. "
    "Answer clearly and concisely. If uncertain, say so explicitly. "
    "You are running via the Google Gemini API (Gemini 3.1 Flash Lite)."
)


@dataclass
class ConversationMemory:
    system_prompt: str = SYSTEM_PROMPT
    history: list[dict] = field(default_factory=list)
    max_turns: int = 10

    def add_user(self, content: str):
        self.history.append({"role": "user", "content": content})

    def add_assistant(self, content: str):
        self.history.append({"role": "assistant", "content": content})

    def get_messages(self) -> list[dict]:
        """Returns trimmed history without system prompt (Gemini takes it separately)."""
        return self.history[-(self.max_turns * 2):]

    def clear(self):
        self.history.clear()
