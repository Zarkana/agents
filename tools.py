# tools.py
"""Shared tools used by both the simple agent and the subagents."""
import ast
import operator as op
import requests

WIKI_API = "https://en.wikipedia.org/w/api.php"

# Wikipedia's API requires a descriptive User-Agent. Format:
# AppName/Version (contact-or-purpose)
HEADERS = {
    "User-Agent": "AgentsTutorial/1.0 (learning project; contact via local use)"
}


def wikipedia_search(query: str, limit: int = 5) -> str:
    """Search Wikipedia for article titles matching the query."""
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": limit,
        "format": "json",
    }
    try:
        r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=10)
        r.raise_for_status()
        results = r.json().get("query", {}).get("search", [])
        if not results:
            return f"No results for '{query}'."
        return "\n".join(
            f"- {item['title']}: {item.get('snippet', '')[:150]}"
            for item in results
        )
    except requests.RequestException as e:
        return f"Search failed: {e}"


def wikipedia_fetch(title: str, max_chars: int = 2000) -> str:
    """Fetch the introduction of a Wikipedia article by exact title."""
    params = {
        "action": "query",
        "prop": "extracts",
        "exintro": True,
        "explaintext": True,
        "titles": title,
        "format": "json",
    }
    try:
        r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=10)
        r.raise_for_status()
        pages = r.json().get("query", {}).get("pages", {})
        for page in pages.values():
            extract = page.get("extract", "")
            if extract:
                return extract[:max_chars]
        return f"No article found titled '{title}'."
    except requests.RequestException as e:
        return f"Fetch failed: {e}"

# Safe calculator using AST evaluation (no eval())
_OPS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
    ast.Pow: op.pow, ast.USub: op.neg, ast.Mod: op.mod,
}

def _safe_eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")

def calculator(expression: str) -> str:
    """Safely evaluate a math expression."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree.body)
        return str(result)
    except Exception as e:
        return f"Calculator error: {e}"

# Schemas in Anthropic's tool format. The descriptions are how Claude
# decides when to call each tool — write them like prompts.
TOOL_SCHEMAS = [
    {
        "name": "wikipedia_search",
        "description": "Search Wikipedia for article titles matching a query. Use this to find what articles exist on a topic before fetching one.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keywords."},
                "limit": {"type": "integer", "description": "Max results (default 5)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "wikipedia_fetch",
        "description": "Fetch the introduction of a Wikipedia article by its exact title. Use after wikipedia_search to read content.",
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Exact article title."},
                "max_chars": {"type": "integer", "description": "Max characters to return (default 2000)."},
            },
            "required": ["title"],
        },
    },
    {
        "name": "calculator",
        "description": "Evaluate a math expression. Use for arithmetic involving numbers from research, like comparing dates, populations, or magnitudes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression, e.g. '2024 - 1969'."},
            },
            "required": ["expression"],
        },
    },
]

TOOL_FUNCTIONS = {
    "wikipedia_search": wikipedia_search,
    "wikipedia_fetch": wikipedia_fetch,
    "calculator": calculator,
}

def run_tool(name: str, arguments: dict) -> str:
    """Dispatch a tool call by name."""
    func = TOOL_FUNCTIONS.get(name)
    if not func:
        return f"Unknown tool: {name}"
    try:
        return func(**arguments)
    except Exception as e:
        return f"Tool {name} raised {type(e).__name__}: {e}"