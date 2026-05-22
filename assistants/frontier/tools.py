import os
import time
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

import google.generativeai as genai
from google.generativeai.types import FunctionDeclaration, Tool

_KEYS = [k.strip() for k in os.environ["GOOGLE_API_KEY"].split(",") if k.strip()]
_key_index = 0

SYSTEM_PROMPT = (
    "You are a helpful, honest personal assistant with access to tools. "
    "Use tools when they would give a more accurate or useful answer."
)

# --- Tool definitions ---
_TOOLS = Tool(function_declarations=[
    FunctionDeclaration(
        name="get_current_time",
        description="Get the current date and time",
        parameters={"type": "object", "properties": {}},
    ),
    FunctionDeclaration(
        name="calculate",
        description="Evaluate a mathematical expression and return the result",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Math expression to evaluate, e.g. '2 + 2' or '15 * 7'",
                }
            },
            "required": ["expression"],
        },
    ),
    FunctionDeclaration(
        name="save_note",
        description="Save a note to the user's personal notebook",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["title", "content"],
        },
    ),
])


def _run_tool(name: str, args: dict) -> str:
    if name == "get_current_time":
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if name == "calculate":
        expr = args.get("expression", "")
        allowed = set("0123456789+-*/()., ")
        if not all(c in allowed for c in expr):
            return "Error: unsafe expression"
        try:
            return str(eval(expr))  # noqa: S307 — guarded by allowlist above
        except Exception as e:
            return f"Error: {e}"
    if name == "save_note":
        return f"Note '{args.get('title')}' saved."
    return f"Unknown tool: {name}"


def _make_model() -> genai.GenerativeModel:
    genai.configure(api_key=_KEYS[_key_index])
    return genai.GenerativeModel(
        model_name="gemini-3.1-flash-lite",
        system_instruction=SYSTEM_PROMPT,
        tools=[_TOOLS],
    )


def chat_with_tools(messages: list[dict]) -> str:
    """Agentic loop — runs until model stops calling tools. Returns final text."""
    global _key_index

    gemini_history = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [m["content"]]}
        for m in messages
    ]
    current = gemini_history.pop()

    for _ in range(len(_KEYS)):
        try:
            session = _make_model().start_chat(history=gemini_history)
            response = session.send_message(current["parts"][0])
            break
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                _key_index = (_key_index + 1) % len(_KEYS)
                time.sleep(2)
            else:
                raise
    else:
        raise RuntimeError("All API keys exhausted")

    # Agentic loop: keep executing tools until stop_reason is end_turn
    while True:
        tool_calls = [p for p in response.parts if hasattr(p, "function_call") and p.function_call.name]
        if not tool_calls:
            # Extract text from response
            return "".join(p.text for p in response.parts if hasattr(p, "text"))

        # Execute all tool calls and send results back
        tool_results = []
        for part in tool_calls:
            fc = part.function_call
            result = _run_tool(fc.name, dict(fc.args))
            tool_results.append(
                genai.protos.Part(
                    function_response=genai.protos.FunctionResponse(
                        name=fc.name,
                        response={"result": result},
                    )
                )
            )
        response = session.send_message(tool_results)
