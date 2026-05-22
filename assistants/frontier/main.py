import os
import sys

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.live import Live
from prompt_toolkit import prompt as pt_prompt
from prompt_toolkit.history import InMemoryHistory

from assistants.frontier.model import GeminiAssistant
from assistants.frontier.memory import ConversationMemory
from assistants.frontier.tools import chat_with_tools
from observability.logger import trace_chat

console = Console()

_HELP = "[dim]Commands: /clear  /tools  /quit[/dim]"


def main():
    console.print(Panel(
        "[bold]✨ Frontier Assistant — Gemini 3.1 Flash Lite[/bold]\n" + _HELP,
        border_style="magenta"
    ))

    model = GeminiAssistant()
    memory = ConversationMemory()
    history = InMemoryHistory()
    use_tools = False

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
        if user_input == "/tools":
            use_tools = not use_tools
            state = "[green]ON[/green]" if use_tools else "[red]OFF[/red]"
            console.print(f"[yellow]Tool use: {state}[/yellow]\n")
            continue

        memory.add_user(user_input)

        if use_tools:
            with console.status("[bold magenta]Thinking (tools enabled)...[/bold magenta]"):
                response_text = chat_with_tools(memory.get_messages())
            console.print(Panel(Markdown(response_text), title="Assistant", border_style="magenta"))
        else:
            response_text = ""
            with Live(console=console, refresh_per_second=15) as live:
                for chunk in model.chat(memory.get_messages(), stream=True):
                    response_text += chunk.text
                    live.update(Panel(
                        Markdown(response_text),
                        title="Assistant",
                        border_style="magenta"
                    ))

        memory.add_assistant(response_text)
        console.print()


if __name__ == "__main__":
    main()
