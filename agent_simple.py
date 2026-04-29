# agent_simple.py
"""A single-agent loop with tools, using the Anthropic SDK directly."""
from dotenv import load_dotenv
load_dotenv()

from anthropic import Anthropic
from tools import TOOL_SCHEMAS, run_tool

MODEL = "claude-opus-4-7"
MAX_TOKENS = 1024

SYSTEM_PROMPT = """You are a helpful research assistant. You have access to Wikipedia
search/fetch tools and a calculator. When answering factual questions, use the tools
to ground your answer in real sources. Cite the article titles you used."""


def run_agent(user_message: str) -> str:
    """Run a single-agent loop until Claude finishes."""
    client = Anthropic()
    messages = [{"role": "user", "content": user_message}]

    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=messages,
        )

        # Append the assistant's response to history
        messages.append({"role": "assistant", "content": response.content})

        # If Claude is done, extract final text and return
        if response.stop_reason == "end_turn":
            return "\n".join(b.text for b in response.content if b.type == "text")

        # Otherwise, Claude wants to call one or more tools
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"  [tool: {block.name}({block.input})]")
                result = run_tool(block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })

        # Feed results back as a user-role message and continue the loop
        messages.append({"role": "user", "content": tool_results})


def main():
    print("Single-agent research assistant. Type 'quit' to exit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit", ""}:
            break
        answer = run_agent(user_input)
        print(f"\nAssistant: {answer}\n")


if __name__ == "__main__":
    main()