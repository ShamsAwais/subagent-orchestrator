# subagent-orchestrator

Lightweight, framework-free **lead / sub-agent orchestration** for LLM agents.

A lead agent splits a task and delegates pieces to sub-agents. Each sub-agent runs in its **own isolated context** (only its system prompt + the delegated task), with its own tool allow-list, step limit, token budget and timeout. Only the sub-agent's final answer flows back to the lead, which keeps the lead's context small on long tasks.

```mermaid
flowchart LR
    U[Task] --> L[Lead agent]
    L -- delegate --> S1[Sub-agent 1<br/>fresh context]
    L -- delegate --> S2[Sub-agent 2<br/>fresh context]
    L -- delegate --> S3[Sub-agent N<br/>fresh context]
    S1 -- summary --> L
    S2 -- summary --> L
    S3 -- summary --> L
    L --> A[Answer]
```

## Features

- Agent loop with parallel tool execution, tool-error feedback, and output truncation
- `@tool` decorator: JSON schema generated from type hints and docstring
- `delegate` tool with parallel sub-agents, capped by `max_parallel`
- Per-agent `max_steps`, `token_budget`, `timeout_s`
- Usage tree: tokens, steps, peak context per agent
- Model-agnostic: any OpenAI-compatible endpoint (OpenAI, Azure OpenAI v1, Ollama, vLLM)
- Sandboxed read-only file tools (path-traversal safe)

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -e ".[dev]"

set OPENAI_API_KEY=...        # or export on Linux/macOS
python examples/repo_explorer.py path/to/repo "How is configuration loaded?"
```

## Usage

```python
from subagent_orchestrator import AgentSpec, OpenAICompatClient, Orchestrator, file_tools

explorer = AgentSpec(
    name="explorer",
    description="Investigates one focused question in the codebase.",
    system_prompt="Explore with your tools and reply with a short summary citing file:line.",
    tools=file_tools("path/to/repo"),
    max_steps=15,
)
lead = AgentSpec(name="lead", system_prompt="Split the question and delegate in parallel.")

result = await Orchestrator(lead, [explorer], OpenAICompatClient("gpt-4o-mini")).run("...")
print(result.output, result.total_usage.total)
```

## Roadmap

- [x] Core agent loop, tools, parallel delegation, budgets, timeouts
- [ ] Benchmark: single agent vs. sub-agents (success rate, tokens, peak context, cost)
- [ ] OpenTelemetry GenAI tracing
- [ ] Context compaction for long-running lead agents
- [ ] MCP tool loading

## Development

```bash
ruff check .
pytest
```

## License

MIT
