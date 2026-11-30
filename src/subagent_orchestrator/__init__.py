"""Lead/sub-agent orchestration with isolated contexts and parallel delegation."""

from .agent import Agent, AgentResult, AgentSpec, Usage
from .builtin_tools import file_tools
from .llm import LLMClient, LLMResponse, OpenAICompatClient, ToolCall
from .orchestrator import Orchestrator
from .tools import Tool, tool

__all__ = [
    "Agent",
    "AgentResult",
    "AgentSpec",
    "LLMClient",
    "LLMResponse",
    "OpenAICompatClient",
    "Orchestrator",
    "Tool",
    "ToolCall",
    "Usage",
    "file_tools",
    "tool",
]

__version__ = "0.1.0"
