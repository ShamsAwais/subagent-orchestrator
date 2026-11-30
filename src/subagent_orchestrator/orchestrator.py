"""Lead agent that delegates work to isolated sub-agents."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable

from .agent import Agent, AgentResult, AgentSpec
from .llm import LLMClient
from .tools import Tool


class Orchestrator:
    """Runs a lead agent equipped with a `delegate` tool.

    Each delegation starts a fresh sub-agent whose context holds only its system prompt and
    the delegated task; only its final answer flows back into the lead's context.
    Multiple `delegate` calls in one turn run concurrently, capped by `max_parallel`.
    """

    def __init__(
        self,
        lead: AgentSpec,
        subagents: list[AgentSpec],
        llm: LLMClient,
        subagent_llm: LLMClient | None = None,
        max_parallel: int = 4,
    ):
        if not subagents:
            raise ValueError("at least one sub-agent spec is required")
        self.lead = lead
        self.subagents = {s.name: s for s in subagents}
        self.llm = llm
        self.subagent_llm = subagent_llm or llm
        self.max_parallel = max_parallel

    async def run(self, task: str) -> AgentResult:
        children: list[AgentResult] = []
        semaphore = asyncio.Semaphore(self.max_parallel)

        async def delegate(agent: str, task: str) -> str:
            spec = self.subagents.get(agent)
            if spec is None:
                return f"Error: unknown sub-agent '{agent}'. Available: {', '.join(self.subagents)}"
            async with semaphore:
                result = await Agent(spec, self.subagent_llm).run(task)
            children.append(result)
            return json.dumps(
                {"agent": result.agent, "stop_reason": result.stop_reason, "output": result.output}
            )

        lead = Agent(self.lead, self.llm, extra_tools=[self._delegate_tool(delegate)])
        result = await lead.run(task)
        result.children = children
        return result

    def _delegate_tool(self, fn: Callable[[str, str], Awaitable[str]]) -> Tool:
        roster = "\n".join(f"- {s.name}: {s.description}" for s in self.subagents.values())
        return Tool(
            name="delegate",
            description=(
                "Hand a self-contained task to a sub-agent. The sub-agent starts with a fresh "
                "context and sees ONLY `task`, so include every detail it needs. Call this "
                "several times in one turn to run sub-agents in parallel.\n"
                f"Available sub-agents:\n{roster}"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "agent": {"type": "string", "enum": list(self.subagents)},
                    "task": {"type": "string"},
                },
                "required": ["agent", "task"],
            },
            fn=fn,
        )
