"""super().step() in an LLMAgent subclass chain must run the memory hooks once."""

import asyncio
import warnings

from mesa.model import Model

from mesa_llm.llm_agent import LLMAgent
from mesa_llm.memory.st_memory import ShortTermMemory
from mesa_llm.reasoning.cot import CoTReasoning

EXPECTED_CONTENT = {
    "message": [{"message": "hi", "sender": 99}],
    "observation": {"base": True},
    "plan": {"child": True},
}


class BaseAgent(LLMAgent):
    def __init__(self, model):
        super().__init__(model, reasoning=CoTReasoning, llm_model="openai/gpt-4o-mini")
        self.memory = ShortTermMemory(agent=self, n=5, display=False)

    def step(self):
        self.memory.add_to_memory("observation", {"base": True})


class ChildAgent(BaseAgent):
    def step(self):
        super().step()
        self.memory.add_to_memory("plan", {"child": True})


def _make_agent():
    agent = ChildAgent(Model(seed=0))
    # A message delivered between steps, as send_message does.
    agent.memory.add_to_memory("message", {"message": "hi", "sender": 99})
    return agent


def test_subclass_super_step_keeps_one_coherent_entry():
    agent = _make_agent()

    agent.step()

    entries = list(agent.memory.short_term_memory)
    assert len(entries) == 1
    assert entries[0].content == EXPECTED_CONTENT
    assert agent.memory.step_content == {}


def test_subclass_super_step_via_default_astep():
    agent = _make_agent()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        asyncio.run(agent.astep())

    entries = list(agent.memory.short_term_memory)
    assert len(entries) == 1
    assert entries[0].content == EXPECTED_CONTENT
    assert agent.memory.step_content == {}
