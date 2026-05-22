import os
import sys

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from prompt_toolkit import prompt as pt_prompt
from prompt_toolkit.history import InMemoryHistory

from assistants.oss.model import QwenAssistant
from assistants.oss.memory import ConversationMemory
from assistants.oss.guardrails import GuardedAssistant

console = Console()


def main():
    console.print(Panel(
        "[bold]🤖 OSS Assistant — Qwen2.5-0.5B-Instruct[/bold]\n"
        "[dim]Safety guardrails: ON  |  Commands: /clear  /quit[/dim]",
        border_style="blue"
    ))
    console.print("[dim]Loading model...[/dim]")

    # Wrap model with guardrails + observability
    base = QwenAssistant()
    model = GuardedAssistant(base)

    memory = ConversationMemory()
    history = InMemoryHistory()

    console.print("[green]Ready.[/green]\n")

    while True:
        try:
            user_input = pt_prompt("You: ", history=history).strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Bye.[/dim]")
            break

        if not user_input:
            continue
        if user_input == "/quit":
            console.print("[dim]Bye.[/dim]")
            break
        if user_input == "/clear":
            memory.clear()
            console.print("[yellow]Conversation cleared.[/yellow]\n")
            continue

        memory.add_user(user_input)
        with console.status("[bold green]Thinking...[/bold green]"):
            response = model.chat(memory.get_messages())
        memory.add_assistant(response)

        console.print(Panel(Markdown(response), title="Assistant", border_style="green"))
        console.print()


if __name__ == "__main__":
    main()
