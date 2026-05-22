import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from assistants.frontier.memory import ConversationMemory

m = ConversationMemory()

# Test 1: empty — no system msg in get_messages (Gemini takes it separately)
assert m.get_messages() == [], f"FAIL: empty, got {m.get_messages()}"

# Test 2: add turns
m.add_user("Hello")
m.add_assistant("Hi!")
msgs = m.get_messages()
assert len(msgs) == 2
assert msgs[0] == {"role": "user", "content": "Hello"}
assert msgs[1] == {"role": "assistant", "content": "Hi!"}

# Test 3: max_turns trimming
m2 = ConversationMemory(max_turns=2)
for i in range(5):
    m2.add_user(f"u{i}")
    m2.add_assistant(f"a{i}")
msgs2 = m2.get_messages()
assert len(msgs2) == 4, f"FAIL: trimming, got {len(msgs2)}"
assert msgs2[0]["content"] == "u3", f"FAIL: oldest kept, got {msgs2[0]['content']}"

# Test 4: clear
m.clear()
assert m.history == []
assert m.get_messages() == []

print("All frontier memory tests passed.")
