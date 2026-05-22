from dataclasses import dataclass, field

SYSTEM_PROMPT = (
    "You are a helpful, honest personal assistant. "
    "Answer clearly and concisely. If you don't know something, say so."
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
        trimmed = self.history[-(self.max_turns * 2):]
        return [{"role": "system", "content": self.system_prompt}] + trimmed

    def clear(self):
        self.history.clear()
