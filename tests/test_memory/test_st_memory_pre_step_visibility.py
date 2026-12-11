"""Messages received before a step must be visible while the step runs."""

from mesa.model import Model

from mesa_llm.llm_agent import LLMAgent
from mesa_llm.memory.st_memory import ShortTermMemory
from mesa_llm.reasoning.react import ReActReasoning


class Listener(LLMAgent):
    def __init__(self, model):
        super().__init__(
            model, reasoning=ReActReasoning, llm_model="openai/gpt-4o-mini"
        )
        self.memory = ShortTermMemory(agent=self, n=5, display=False)
        self.seen_history = None
        self.seen_prompt = None

    def step(self):
        # What ReActReasoning feeds the LLM during the step.
        self.seen_history = self.memory.get_communication_history()
        self.seen_prompt = self.memory.get_prompt_ready()


class Sender(LLMAgent):
    def __init__(self, model):
        super().__init__(
            model, reasoning=ReActReasoning, llm_model="openai/gpt-4o-mini"
        )
        self.memory = ShortTermMemory(agent=self, n=5, display=False)


def test_message_received_before_step_is_visible_during_step():
    model = Model(seed=0)
    sender, listener = Sender(model), Listener(model)

    sender.send_message("meet at the river", [listener])
    listener.step()

    assert "meet at the river" in listener.seen_history
    assert "meet at the river" in listener.seen_prompt
