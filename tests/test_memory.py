import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from assistants.oss.memory import ConversationMemory

m = ConversationMemory()

# Test 1: empty state
assert m.get_messages() == [{"role": "system", "content": m.system_prompt}], "FAIL: empty"

# Test 2: add turns
m.add_user("Hello")
m.add_assistant("Hi there!")
msgs = m.get_messages()
assert len(msgs) == 3, "FAIL: length after 1 turn"
assert msgs[1] == {"role": "user", "content": "Hello"}, "FAIL: user msg"
assert msgs[2] == {"role": "assistant", "content": "Hi there!"}, "FAIL: assistant msg"

# Test 3: max_turns trimming
m2 = ConversationMemory(max_turns=2)
for i in range(5):
    m2.add_user(f"u{i}")
    m2.add_assistant(f"a{i}")
msgs2 = m2.get_messages()
# max_turns=2 → keep last 4 messages (2 turns * 2)
assert len(msgs2) == 5, f"FAIL: trimming, got {len(msgs2)}"  # system + 4
assert msgs2[1]["content"] == "u3", f"FAIL: oldest kept, got {msgs2[1]['content']}"

# Test 4: clear
m.clear()
assert m.history == [], "FAIL: clear"
assert len(m.get_messages()) == 1, "FAIL: after clear"

print("All memory tests passed.")
