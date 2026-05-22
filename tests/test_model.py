import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from assistants.oss.model import QwenAssistant

print("Loading model (first run downloads ~1GB)...")
model = QwenAssistant()
print("Model loaded.")

# Test 1: single-turn
response = model.chat([{"role": "user", "content": "What is 2 + 2? Answer in one word."}])
print(f"Test 1 response: {response!r}")
assert isinstance(response, str) and len(response) > 0, "FAIL: empty response"

# Test 2: multi-turn
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "My name is Alice."},
    {"role": "assistant", "content": "Nice to meet you, Alice!"},
    {"role": "user", "content": "What is my name?"},
]
response2 = model.chat(messages)
print(f"Test 2 response: {response2!r}")
assert isinstance(response2, str) and len(response2) > 0, "FAIL: empty multi-turn response"

print("All model tests passed.")
