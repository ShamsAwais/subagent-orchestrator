import asyncio

from fakes import FakeLLM, call, text

from subagent_orchestrator import Agent, AgentSpec, tool


@tool
def add(a: int, b: int = 0) -> int:
    """Add two integers."""
    return a + b


def run(spec: AgentSpec, llm: FakeLLM, task: str = "task"):
    return asyncio.run(Agent(spec, llm).run(task))


def test_tool_schema_from_signature():
    fn = add.schema()["function"]
    assert fn["name"] == "add"
    assert fn["description"] == "Add two integers."
    assert fn["parameters"]["properties"] == {"a": {"type": "integer"}, "b": {"type": "integer"}}
    assert fn["parameters"]["required"] == ["a"]


def test_runs_tool_then_answers():
    llm = FakeLLM([call("add", a=2, b=3), text("5")])
    result = run(AgentSpec(name="a", system_prompt="s", tools=[add]), llm)

    assert (result.output, result.stop_reason, result.steps) == ("5", "completed", 2)
    tool_call_id = llm.calls[1][-2]["tool_calls"][0]["id"]
    assert llm.calls[1][-1] == {"role": "tool", "tool_call_id": tool_call_id, "content": "5"}
    assert result.usage.total == 30


def test_raw_assistant_message_is_echoed_verbatim():
    first = call("add", a=1)
    first.raw_message = {"role": "assistant", "tool_calls": [], "extra_content": {"sig": "x"}}
    llm = FakeLLM([first, text("ok")])
    run(AgentSpec(name="a", system_prompt="s", tools=[add]), llm)
    assert llm.calls[1][2] == first.raw_message


def test_tool_errors_are_fed_back_to_model():
    llm = FakeLLM([call("add"), call("missing"), text("done")])
    result = run(AgentSpec(name="a", system_prompt="s", tools=[add]), llm)

    assert result.stop_reason == "completed"
    assert llm.calls[1][-1]["content"].startswith("Error: TypeError")
    assert "unknown tool 'missing'" in llm.calls[2][-1]["content"]


def test_stops_at_max_steps():
    llm = FakeLLM(lambda _: call("add", a=1))
    result = run(AgentSpec(name="a", system_prompt="s", tools=[add], max_steps=3), llm)
    assert (result.stop_reason, result.steps) == ("max_steps", 3)


def test_stops_when_token_budget_exceeded():
    llm = FakeLLM(lambda _: call("add", a=1))
    result = run(AgentSpec(name="a", system_prompt="s", tools=[add], token_budget=40), llm)
    assert (result.stop_reason, result.steps) == ("budget_exceeded", 3)


def test_long_tool_output_is_truncated():
    @tool
    def big() -> str:
        """Return a large payload."""
        return "x" * 100

    llm = FakeLLM([call("big"), text("ok")])
    run(AgentSpec(name="a", system_prompt="s", tools=[big], max_tool_output_chars=10), llm)
    assert llm.calls[1][-1]["content"] == "x" * 10 + "\n... [truncated 90 chars]"
