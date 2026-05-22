import sys, os
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dotenv import load_dotenv
load_dotenv()

from assistants.frontier.tools import chat_with_tools, _run_tool

# --- Unit test tool execution (no API needed) ---
from datetime import datetime
t = _run_tool("get_current_time", {})
assert len(t) > 0 and "-" in t, f"FAIL: time, got {t}"
print(f"get_current_time: {t}")

c = _run_tool("calculate", {"expression": "6 * 7"})
assert c == "42", f"FAIL: calculate, got {c}"
print(f"calculate 6*7: {c}")

c2 = _run_tool("calculate", {"expression": "import os"})
assert "Error" in c2, f"FAIL: unsafe expr not blocked"
print(f"unsafe expr blocked: {c2}")

n = _run_tool("save_note", {"title": "Test", "content": "Hello"})
assert "saved" in n.lower(), f"FAIL: save_note, got {n}"
print(f"save_note: {n}")

# --- API test: calculate via tool call ---
print("\nTesting API tool call (calculate)...", flush=True)
result = chat_with_tools([{"role": "user", "content": "What is 123 * 456?"}])
print(f"Response: {result}", flush=True)
assert "56088" in result.replace(",", ""), f"FAIL: expected 56088 in response, got {result}"

# --- API test: get_current_time ---
print("\nTesting API tool call (get_current_time)...", flush=True)
result2 = chat_with_tools([{"role": "user", "content": "What time is it right now?"}])
print(f"Response: {result2}", flush=True)
assert len(result2) > 0, "FAIL: empty response"

print("\nAll tools tests passed.", flush=True)
