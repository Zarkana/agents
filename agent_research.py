# agent_research.py
"""Orchestrator + subagents using the Anthropic SDK directly."""
import asyncio
from dotenv import load_dotenv
load_dotenv()

from anthropic import AsyncAnthropic
from tools import TOOL_SCHEMAS, run_tool

ORCHESTRATOR_MODEL = "claude-opus-4-7"
SUBAGENT_MODEL = "claude-sonnet-4-6"  # Faster/cheaper for focused subtasks
MAX_TOKENS = 2048

# ---------- Orchestrator setup ----------

ORCHESTRATOR_SYSTEM = """You are a lead research orchestrator. Given a research question:

1. Decompose it into 2-4 focused, non-overlapping subtopics that together cover the question.
2. For each subtopic, call the `delegate_research` tool with:
   - `subtopic`: a short label
   - `focus`: a clear, specific instruction telling the subagent exactly what to find
3. After receiving all subagent reports, synthesize them into a coherent final answer.
   Cite which subagent's findings each claim came from.

Make subtopic prompts SPECIFIC. Vague prompts produce duplicated or shallow research.
Good: "Find the major causes of the 2008 financial crisis, focused on regulatory failures."
Bad:  "Research the 2008 financial crisis."

Call all `delegate_research` tools in a single turn so they run in parallel."""

DELEGATE_TOOL = {
    "name": "delegate_research",
    "description": (
        "Spawn a subagent to research one focused subtopic. The subagent has its own "
        "Wikipedia tools and returns a concise summary. Call this multiple times in "
        "one turn to research subtopics in parallel."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "subtopic": {"type": "string", "description": "Short subtopic label."},
            "focus": {
                "type": "string",
                "description": "Specific instruction for the subagent — what to find and why.",
            },
        },
        "required": ["subtopic", "focus"],
    },
}

# ---------- Subagent ----------

SUBAGENT_SYSTEM = """You are a focused research subagent. You receive ONE specific research
focus and must return a concise (3-6 sentence) summary using Wikipedia tools.

- Search first to find relevant article titles.
- Fetch one or two of the most relevant articles.
- Synthesize findings into a tight summary.
- Note which articles you used.
- Do NOT exceed your scope. Only research the focus you were given."""


async def run_subagent(client: AsyncAnthropic, subtopic: str, focus: str) -> str:
    """One subagent: a self-contained agentic loop researching one focus."""
    print(f"  [subagent START: {subtopic}]")
    messages = [{"role": "user", "content": f"Research focus: {focus}"}]

    for _ in range(8):  # Safety cap on loop iterations
        response = await client.messages.create(
            model=SUBAGENT_MODEL,
            max_tokens=MAX_TOKENS,
            system=SUBAGENT_SYSTEM,
            tools=TOOL_SCHEMAS,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            text = "\n".join(b.text for b in response.content if b.type == "text")
            print(f"  [subagent DONE: {subtopic}]")
            return text

        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                # Tools are sync; run in a thread to avoid blocking the event loop
                result = await asyncio.to_thread(run_tool, block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })
        messages.append({"role": "user", "content": tool_results})

    return f"[Subagent '{subtopic}' hit iteration limit without finishing.]"


# ---------- Orchestrator loop ----------

async def run_orchestrator(user_question: str) -> str:
    client = AsyncAnthropic()
    messages = [{"role": "user", "content": user_question}]

    while True:
        response = await client.messages.create(
            model=ORCHESTRATOR_MODEL,
            max_tokens=MAX_TOKENS,
            system=ORCHESTRATOR_SYSTEM,
            tools=[DELEGATE_TOOL],
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            return "\n".join(b.text for b in response.content if b.type == "text")

        # Collect all delegate_research calls and run them in parallel
        delegations = [
            (block.id, block.input["subtopic"], block.input["focus"])
            for block in response.content
            if block.type == "tool_use" and block.name == "delegate_research"
        ]

        if not delegations:
            # Unexpected tool call; bail
            return "[Orchestrator emitted no recognized tool calls.]"

        print(f"\n[Orchestrator delegating {len(delegations)} subagents in parallel]")

        # Run all subagents concurrently
        summaries = await asyncio.gather(*[
            run_subagent(client, subtopic, focus)
            for _, subtopic, focus in delegations
        ])

        # Build tool_result blocks matched by id
        tool_results = [
            {
                "type": "tool_result",
                "tool_use_id": call_id,
                "content": f"=== Subagent '{subtopic}' ===\n{summary}",
            }
            for (call_id, subtopic, _), summary in zip(delegations, summaries)
        ]
        messages.append({"role": "user", "content": tool_results})


async def main():
    print("Multi-agent research assistant. Ask a research question.")
    print("Type 'quit' to exit.\n")
    while True:
        user_input = input("Research question: ").strip()
        if user_input.lower() in {"quit", "exit", ""}:
            break
        answer = await run_orchestrator(user_input)
        print(f"\n=== Final Report ===\n{answer}\n")


if __name__ == "__main__":
    asyncio.run(main())