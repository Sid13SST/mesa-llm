"""step_agents_parallel_sync must surface an agent's own RuntimeError."""

import asyncio
import warnings

import pytest
from mesa.agent import Agent
from mesa.model import Model

from mesa_llm.parallel_stepping import step_agents_parallel_sync


class FailingAgent(Agent):
    def __init__(self, model):
        super().__init__(model)
        self.calls = 0

    async def astep(self):
        self.calls += 1
        raise RuntimeError("agent step failed: out of resources")


class CountingAgent(Agent):
    def __init__(self, model):
        super().__init__(model)
        self.calls = 0

    async def astep(self):
        self.calls += 1


def _make_agents():
    model = Model(seed=0)
    return [FailingAgent(model), CountingAgent(model)]


def test_agent_runtime_error_propagates_inside_running_loop():
    agents = _make_agents()

    async def caller():  # e.g. a notebook or an async visualization server
        step_agents_parallel_sync(agents)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeError, match="agent step failed"):
            asyncio.run(caller())

    assert [agent.calls for agent in agents] == [1, 1]


def test_agent_runtime_error_propagates_without_running_loop():
    agents = _make_agents()

    with pytest.raises(RuntimeError, match="agent step failed"):
        step_agents_parallel_sync(agents)

    assert [agent.calls for agent in agents] == [1, 1]
