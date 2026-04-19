import requests
from rich.console import Console
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Agent:
    model: str = "qwen3.5"
    base_url: str = (
        "http://127.0.0.1:1234/v1"  # qwen server url running on local machine
    )
    api_key: str = field(default="NO_API_KEY", repr=False)
    messages: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")

    # The chat method sends query gets response and also updates the conversation history
    def chat(self, user_message: str) -> str:
        self.messages.append({"role": "user", "content": user_message})
        url = f"{self.base_url}/chat/completions"  # local llm api endpoint
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        r = requests.post(
            url,
            json={
                "model": self.model,
                "messages": self.messages,
            },
            timeout=300,
            headers=headers,
        )
        r.raise_for_status()  # Raise an exception if the request was unsuccessful
        data = r.json()
        choices = data.get("choices")

        if not choices:
            raise RuntimeError("Model response does not contain choices")

        message = choices[0].get("message")
        if message is None:
            raise RuntimeError("Model response does not contain message")

        response = message.get("content") or ""
        self.messages.append({"role": "assistant", "content": response})
        return response


def main() -> None:
    agent = Agent(model="qwen3.5")
    console = Console()

    while True:
        console.print("[bold green]You:[/bold green]", end="")
        user_input = console.input()
        if user_input.lower() in ["exit", "quit"]:
            console.print("[dim]Goodbye![/dim]")
            return

        with console.status("[dim]Thinking...[/dim]", spinner="arc"):
            response = agent.chat(user_input).strip()

        console.print(f"[bold green]Qwen:[/bold green] {response}")


if __name__ == "__main__":
    main()
