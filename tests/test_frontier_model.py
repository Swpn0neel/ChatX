import sys, os
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dotenv import load_dotenv
load_dotenv()

# Test 1: import
print("Testing import...", flush=True)
from assistants.frontier.model import GeminiAssistant
print("Import OK.", flush=True)

# Test 2: API key present
api_key = os.environ.get("GOOGLE_API_KEY", "")
assert api_key and api_key != "your_gemini_api_key_here", \
    "FAIL: GOOGLE_API_KEY not set in .env"
print("API key present.", flush=True)

# Test 3: model instantiation
print("Instantiating model...", flush=True)
model = GeminiAssistant()
print("Model instantiated.", flush=True)

# Test 4: single-turn API call
print("Sending test message...", flush=True)
response = model.chat([{"role": "user", "content": "Reply with exactly one word: Hello"}])
text = response.text
print(f"Response: {text!r}", flush=True)
assert isinstance(text, str) and len(text) > 0, "FAIL: empty response"

# Test 5: streaming
print("Testing streaming...", flush=True)
chunks = []
for chunk in model.chat(
    [{"role": "user", "content": "Count to 3, one number per line."}],
    stream=True
):
    chunks.append(chunk.text)
full = "".join(chunks)
print(f"Streamed response: {full!r}", flush=True)
assert len(chunks) > 0 and len(full) > 0, "FAIL: no stream chunks"

print("All frontier model tests passed.", flush=True)
