"""A lead agent answers a codebase question by delegating exploration to parallel sub-agents.

Usage:
    python examples/repo_explorer.py <repo_path> "How is configuration loaded?"

Env: LLM_MODEL, OPENAI_API_KEY, and optionally OPENAI_BASE_URL (Azure OpenAI v1, Ollama, vLLM)
and MAX_PARALLEL (default 4; lower it on rate-limited free tiers).
"""

from __future__ import annotations

import asyncio
import os
import sys

from openai import APIStatusError

from subagent_orchestrator import (
    AgentResult,
    AgentSpec,
    OpenAICompatClient,
    Orchestrator,
    file_tools,
)


def print_tree(result: AgentResult, indent: int = 0) -> None:
    pad = "  " * indent
    print(
        f"{pad}- {result.agent}: {result.stop_reason}, steps={result.steps}, "
        f"tokens={result.usage.total}, peak_context={result.peak_context_tokens}"
    )
    for child in result.children:
        print_tree(child, indent + 1)


async def main(repo: str, question: str) -> None:
    llm = OpenAICompatClient(model=os.environ.get("LLM_MODEL", "gpt-4o-mini"))

    explorer = AgentSpec(
        name="explorer",
        description="Investigates one focused question in the codebase using file tools.",
        system_prompt=(
            "You are a code exploration sub-agent. Use list_dir, search and read_file to "
            "investigate the task. Reply with a concise summary (max 200 words) citing "
            "file:line evidence. Do not paste large code blocks."
        ),
        tools=file_tools(repo),
        max_steps=15,
        timeout_s=180,
    )
    lead = AgentSpec(
        name="lead",
        system_prompt=(
            "You are a lead engineer answering questions about a codebase. You cannot read "
            "files yourself. Split the question into focused, independent sub-tasks, delegate "
            "them to explorer sub-agents in parallel, then synthesize a final answer with "
            "file:line references."
        ),
        max_steps=8,
    )

    max_parallel = int(os.environ.get("MAX_PARALLEL", "4"))
    orchestrator = Orchestrator(lead=lead, subagents=[explorer], llm=llm, max_parallel=max_parallel)
    try:
        result = await orchestrator.run(question)
    except APIStatusError as e:
        sys.exit(f"LLM API error {e.status_code}: {e.response.text}")
    print(result.output, "\n")
    print_tree(result)
    print(f"\nTotal tokens: {result.total_usage.total}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    asyncio.run(main(sys.argv[1], sys.argv[2]))
