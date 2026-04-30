# Agents Tutorial: Research Assistant (Single-Agent + Multi-Agent)

A hands-on implementation of agent loops and the orchestrator–workers pattern using the Anthropic SDK directly. Built in two stages: a single agent with tools, then a multi-agent system where a lead orchestrator delegates research to parallel subagents.

## How It Works

**Stage A: Single-agent loop (`agent_simple.py`):** A Claude agent with three tools (Wikipedia search, Wikipedia fetch, calculator) loops through tool calls until it has enough information to answer.

**Stage B: Orchestrator + subagents (`agent_research.py`):** A lead agent decomposes a research question into focused subtopics, spawns a fresh subagent for each (running in parallel), and synthesizes their summaries into a final report. Each subagent has its own context window and only sees its own slice of the problem.

The agent loop in both stages is the same shape: model emits `tool_use` blocks → host executes tools → results sent back as `tool_result` blocks → repeat until `stop_reason == "end_turn"`.

## Repository Structure

```
agents-tutorial/
├── .env                 # Your Anthropic API key (gitignored)
├── tools.py             # Shared tool definitions and schemas
├── agent_simple.py      # Stage A: single-agent loop
├── agent_research.py    # Stage B: orchestrator + parallel subagents
└── test_setup.py        # Verifies environment and dependencies
```

**`tools.py`**: Three tools (`wikipedia_search`, `wikipedia_fetch`, `calculator`) with their JSON schemas and a `run_tool()` dispatcher. Both stages import from this file.

**`agent_simple.py`**: Demonstrates the bare agent loop: one model, one set of tools, looping until done.

**`agent_research.py`**: Builds on Stage A. The orchestrator's only tool is `delegate_research(subtopic, focus)`, which spawns a subagent (itself a Stage A–style loop) with the Wikipedia tools. Subagents run concurrently via `asyncio.gather`.

## Setup

Assumes Windows 11 + Git Bash. Adapt paths for other shells.

```bash
cd ~/Documents/Repos/ai-practice/agents-tutorial
python -m venv venv
source venv/Scripts/activate
pip install --upgrade pip
pip install anthropic python-dotenv requests
```

Create a `.env` file with your [Anthropic API key](https://console.anthropic.com/settings/keys):

```
ANTHROPIC_API_KEY=your-key-here
```

Verify:

```bash
python test_setup.py
```

You should see `All good`.

**VS Code users:** **Ctrl+Shift+P** → **Python: Select Interpreter** → pick the **Workspace** entry (`./venv/Scripts/python.exe`) to silence Pylance warnings.

## Usage

### Stage A — Single Agent

```bash
python agent_simple.py
```

Try:

```
You: When did the Apollo 11 mission land on the moon, and how many years ago was that from 2024?
You: What is the population of Tokyo, and how does it compare to New York?
```

You'll see `[tool: ...]` lines as the agent searches, fetches, and calculates. Type `quit` to exit.

### Stage B — Orchestrator + Subagents

```bash
python agent_research.py
```

Use a question broad enough to decompose into subtopics:

```
Research question: What were the major causes and consequences of the fall of the Roman Empire?
```

You'll see the orchestrator delegate 2-4 subagents in parallel, each researching one focused angle, then a synthesized final report. Subagents print `START` and `DONE` lines as they finish, note they often complete in different orders because they run concurrently.

### When to Use Which

- **Single agent**: Factual questions, narrow lookups, anything sequential.
- **Multi-agent**: Broad research questions that decompose into independent subtopics. Roughly 15× the token cost of a single agent, so use when the depth justifies it.

## Tuning

**Tool descriptions in `tools.py`**: These are how the model decides *when* to call each tool. They function as prompts; treat them as such.

**`agent_simple.py`**: `MODEL` and `MAX_TOKENS`. Swap to `claude-sonnet-4-6` (faster/cheaper) or `claude-haiku-4-5-20251001` (fastest) if Opus is overkill.

**`agent_research.py`:**
- `ORCHESTRATOR_MODEL` (default Opus): The orchestrator benefits from a smarter model since it plans and synthesizes.
- `SUBAGENT_MODEL` (default Sonnet): Subagents handle focused tasks; cheaper models often suffice.
- `ORCHESTRATOR_SYSTEM`: The single most impactful prompt in the system. Vague guidance produces duplicated or shallow subagent work. Be specific about decomposition rules and non-overlap.
- `SUBAGENT_SYSTEM`: Defines the subagent's scope and output format. The "Do NOT exceed your scope" instruction matters; subagents will otherwise expand opportunistically.
- `for _ in range(8)` in `run_subagent`: Iteration cap preventing runaway loops. Raise for deeper research, lower for tighter control.

**Adding tools**: Add a function in `tools.py`, append to `TOOL_SCHEMAS`, register in `TOOL_FUNCTIONS`. Both stages will pick it up automatically.