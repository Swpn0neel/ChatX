import sys, os
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dotenv import load_dotenv
load_dotenv()

from assistants.frontier.model import GeminiAssistant
from assistants.frontier.memory import ConversationMemory

model = GeminiAssistant()
memory = ConversationMemory()

# Turn 1
memory.add_user("My name is Alice. What is the capital of France?")
print("Turn 1 sending...", flush=True)
response1 = model.chat(memory.get_messages()).text
memory.add_assistant(response1)
print(f"Turn 1: {response1}", flush=True)
assert "paris" in response1.lower(), f"FAIL: expected Paris, got {response1}"

# Turn 2: memory retention
memory.add_user("What is my name?")
print("Turn 2 sending...", flush=True)
response2 = model.chat(memory.get_messages()).text
memory.add_assistant(response2)
print(f"Turn 2: {response2}", flush=True)
assert "alice" in response2.lower(), f"FAIL: expected Alice, got {response2}"

# /clear equivalent
memory.clear()
assert memory.get_messages() == []

# Streaming path
memory.add_user("Count to 3.")
chunks = []
for chunk in model.chat(memory.get_messages(), stream=True):
    chunks.append(chunk.text)
assert len(chunks) > 0

print("PASSED: frontier end-to-end smoke test.", flush=True)
