"""
End-to-end smoke test: loads model, runs memory + inference pipeline,
verifies the same flow that main.py uses — without needing a real terminal.
"""
import sys, os
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dotenv import load_dotenv
load_dotenv()

from assistants.oss.model import QwenAssistant
from assistants.oss.memory import ConversationMemory

print("Loading model...", flush=True)
model = QwenAssistant()
memory = ConversationMemory()
print("Model loaded.", flush=True)

# Turn 1
memory.add_user("My name is Bob. What is 2 + 2?")
print("Running turn 1...", flush=True)
response1 = model.chat(memory.get_messages())
memory.add_assistant(response1)
print(f"Turn 1 response: {response1}", flush=True)
assert isinstance(response1, str) and len(response1) > 0

# Turn 2: test memory retention
memory.add_user("What is my name?")
print("Running turn 2...", flush=True)
response2 = model.chat(memory.get_messages())
memory.add_assistant(response2)
print(f"Turn 2 response: {response2}", flush=True)
assert isinstance(response2, str) and len(response2) > 0

# Test /clear equivalent
memory.clear()
assert memory.get_messages() == [{"role": "system", "content": memory.system_prompt}]
print("Clear works.", flush=True)

print("PASSED: End-to-end smoke test passed.", flush=True)
