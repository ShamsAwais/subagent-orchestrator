"""Scripted LLM client for deterministic tests."""

from __future__ import annotations

import copy
import inspect
import itertools
import json
from collections.abc import Callable
from typing import Any

from subagent_orchestrator import LLMResponse, ToolCall

_ids = itertools.count()


def text(content: str) -> LLMResponse:
    return LLMResponse(content=content, input_tokens=10, output_tokens=5)


def calls(*items: tuple[str, dict[str, Any]]) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[
            ToolCall(id=f"call_{next(_ids)}", name=name, arguments=json.dumps(args))
            for name, args in items
        ],
        input_tokens=10,
        output_tokens=5,
    )


def call(name: str, **args: Any) -> LLMResponse:
    return calls((name, args))


class FakeLLM:
    """Returns queued responses, or delegates to a (sync or async) responder function."""

    def __init__(self, responder: list[LLMResponse] | Callable[[list[dict]], Any]):
        self.responder = responder
        self.calls: list[list[dict[str, Any]]] = []

    async def complete(self, messages, tools):
        self.calls.append(copy.deepcopy(messages))
        if isinstance(self.responder, list):
            return self.responder.pop(0)
        resp = self.responder(messages)
        return await resp if inspect.isawaitable(resp) else resp
