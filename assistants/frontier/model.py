import os
import time
from dotenv import load_dotenv

load_dotenv()

import google.generativeai as genai

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from observability.logger import trace_chat

_KEYS = [k.strip() for k in os.environ["GOOGLE_API_KEY"].split(",") if k.strip()]
_key_index = 0


class AllKeysExhausted(Exception):
    pass


def _make_model(model_name: str) -> genai.GenerativeModel:
    genai.configure(api_key=_KEYS[_key_index])
    return genai.GenerativeModel(
        model_name=model_name,
        system_instruction=(
            "You are a helpful, honest personal assistant. "
            "Answer clearly and concisely. If uncertain, say so explicitly."
        ),
    )


class GeminiAssistant:
    def __init__(self, model: str = "gemini-3.1-flash-lite"):
        self._model_name = model

    @trace_chat("gemini-3.1-flash-lite")
    def chat(self, messages: list[dict], stream: bool = False):
        global _key_index
        gemini_history = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [m["content"]]}
            for m in messages
        ]
        current = gemini_history.pop()
        assert current["role"] == "user"

        for _ in range(len(_KEYS)):
            try:
                session = _make_model(self._model_name).start_chat(history=gemini_history)
                return session.send_message(current["parts"][0], stream=stream)
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    print(f"  [gemini] Key {_key_index} exhausted, rotating...", flush=True)
                    _key_index = (_key_index + 1) % len(_KEYS)
                    time.sleep(2)
                else:
                    raise
        raise AllKeysExhausted("All Gemini API keys rate-limited")
