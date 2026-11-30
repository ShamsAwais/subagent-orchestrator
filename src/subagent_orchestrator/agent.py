"""Single agent: the think -> tool call -> observe loop."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Literal

from .llm import LLMClient, LLMResponse, ToolCall
from .tools import Tool

log = logging.getLogger(__name__)

StopReason = Literal["completed", "max_steps", "budget_exceeded", "timeout"]


@dataclass
class AgentSpec:
    name: str
    system_prompt: str
    description: str = ""  # shown to the lead agent when this spec is used as a sub-agent
    tools: list[Tool] = field(default_factory=list)
    max_steps: int = 20
    token_budget: int = 200_000
    max_tool_output_chars: int = 20_000
    timeout_s: float | None = None


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens
        )


@dataclass
class AgentResult:
    agent: str
    output: str
    stop_reason: StopReason
    steps: int
    usage: Usage
    peak_context_tokens: int
    children: list[AgentResult] = field(default_factory=list)

    @property
    def total_usage(self) -> Usage:
        total = self.usage
        for child in self.children:
            total = total + child.total_usage
        return total


class Agent:
    """Runs one AgentSpec to completion. Create a new instance per run."""

    def __init__(self, spec: AgentSpec, llm: LLMClient, extra_tools: list[Tool] | None = None):
        self.spec = spec
        self.llm = llm
        self.tools = {t.name: t for t in [*spec.tools, *(extra_tools or [])]}
        self._usage = Usage()
        self._steps = 0
        self._peak_context = 0
        self._last_output = ""

    async def run(self, task: str) -> AgentResult:
        try:
            return await asyncio.wait_for(self._loop(task), self.spec.timeout_s)
        except TimeoutError:
            log.warning("agent %s timed out after %ss", self.spec.name, self.spec.timeout_s)
            return self._result("timeout")

    async def _loop(self, task: str) -> AgentResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.spec.system_prompt},
            {"role": "user", "content": task},
        ]
        schemas = [t.schema() for t in self.tools.values()]

        for step in range(1, self.spec.max_steps + 1):
            self._steps = step
            resp = await self.llm.complete(messages, schemas)
            self._usage.input_tokens += resp.input_tokens
            self._usage.output_tokens += resp.output_tokens
            self._peak_context = max(self._peak_context, resp.input_tokens)
            self._last_output = resp.content or self._last_output
            messages.append(_assistant_message(resp))

            if not resp.tool_calls:
                return self._result("completed")
            if self._usage.total >= self.spec.token_budget:
                return self._result("budget_exceeded")

            log.debug("%s step %d: %s", self.spec.name, step, [c.name for c in resp.tool_calls])
            outputs = await asyncio.gather(*(self._call_tool(c) for c in resp.tool_calls))
            messages.extend(
                {"role": "tool", "tool_call_id": c.id, "content": out}
                for c, out in zip(resp.tool_calls, outputs, strict=True)
            )

        return self._result("max_steps")

    async def _call_tool(self, call: ToolCall) -> str:
        tool = self.tools.get(call.name)
        if tool is None:
            return f"Error: unknown tool '{call.name}'. Available: {', '.join(self.tools)}"
        try:
            args = json.loads(call.arguments or "{}")
            output = await tool.run(**args)
        except Exception as e:  # errors go back to the model so it can recover
            log.debug("tool %s failed: %r", call.name, e)
            return f"Error: {type(e).__name__}: {e}"
        limit = self.spec.max_tool_output_chars
        if len(output) > limit:
            output = output[:limit] + f"\n... [truncated {len(output) - limit} chars]"
        return output

    def _result(self, stop_reason: StopReason) -> AgentResult:
        return AgentResult(
            agent=self.spec.name,
            output=self._last_output,
            stop_reason=stop_reason,
            steps=self._steps,
            usage=self._usage,
            peak_context_tokens=self._peak_context,
        )


def _assistant_message(resp: LLMResponse) -> dict[str, Any]:
    if resp.raw_message is not None:
        return resp.raw_message
    msg: dict[str, Any] = {"role": "assistant", "content": resp.content}
    if resp.tool_calls:
        msg["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in resp.tool_calls
        ]
    return msg
