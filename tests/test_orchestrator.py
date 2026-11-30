import asyncio
import json

from fakes import FakeLLM, call, calls, text

from subagent_orchestrator import AgentSpec, Orchestrator

LEAD = AgentSpec(name="lead", system_prompt="LEAD")
WORKER = AgentSpec(name="worker", system_prompt="WORKER", description="does work")


def delegations(*tasks: str):
    return calls(*(("delegate", {"agent": "worker", "task": t}) for t in tasks))


def test_parallel_delegation_with_isolated_contexts():
    lead_llm = FakeLLM([delegations("A", "B"), text("A+B")])
    worker_llm = FakeLLM(lambda m: text(f"done {m[-1]['content']}"))

    result = asyncio.run(Orchestrator(LEAD, [WORKER], lead_llm, worker_llm).run("big task"))

    assert result.output == "A+B"
    assert sorted(c.output for c in result.children) == ["done A", "done B"]
    # each sub-agent sees only its own system prompt + delegated task
    for messages in worker_llm.calls:
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[0]["content"] == "WORKER"
    returned = [json.loads(m["content"]) for m in lead_llm.calls[1] if m["role"] == "tool"]
    assert sorted(r["output"] for r in returned) == ["done A", "done B"]
    assert result.total_usage.total == 4 * 15


def test_max_parallel_limits_concurrency():
    active = peak = 0

    async def worker(_):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return text("ok")

    lead_llm = FakeLLM([delegations("1", "2", "3", "4"), text("done")])
    orch = Orchestrator(LEAD, [WORKER], lead_llm, FakeLLM(worker), max_parallel=2)
    result = asyncio.run(orch.run("task"))

    assert len(result.children) == 4
    assert peak == 2


def test_subagent_timeout_is_reported_to_lead():
    async def slow(_):
        await asyncio.sleep(1)
        return text("late")

    worker = AgentSpec(name="worker", system_prompt="W", timeout_s=0.05)
    lead_llm = FakeLLM([delegations("x"), text("gave up")])
    result = asyncio.run(Orchestrator(LEAD, [worker], lead_llm, FakeLLM(slow)).run("task"))

    assert result.children[0].stop_reason == "timeout"
    assert json.loads(lead_llm.calls[1][-1]["content"])["stop_reason"] == "timeout"


def test_unknown_subagent_returns_error():
    lead_llm = FakeLLM([call("delegate", agent="nope", task="x"), text("ok")])
    result = asyncio.run(Orchestrator(LEAD, [WORKER], lead_llm).run("task"))

    assert result.children == []
    assert "unknown sub-agent 'nope'" in lead_llm.calls[1][-1]["content"]
