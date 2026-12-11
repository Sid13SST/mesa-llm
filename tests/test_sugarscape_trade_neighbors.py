from unittest.mock import Mock

from mesa.model import Model
from mesa.space import MultiGrid

from examples.sugarscrap_g1mt.actions import propose_trade
from examples.sugarscrap_g1mt.agents import Trader
from mesa_llm.reasoning.react import ReActReasoning


class NoOpMemory:
    def process_step(self, *args, **kwargs):
        pass

    async def aprocess_step(self, *args, **kwargs):
        pass

    def add_to_memory(self, *args, **kwargs):
        pass

    async def aadd_to_memory(self, *args, **kwargs):
        pass


class TradeTestModel(Model):
    def __init__(self, seed=42):
        super().__init__(seed=seed)
        self.grid = MultiGrid(6, 6, torus=False)
        self.total_sugar_harvested = 0
        self.total_spice_harvested = 0


def make_trader(model, pos, *, vision=1, sugar=10, spice=10):
    trader = Trader(
        model=model,
        reasoning=ReActReasoning,
        llm_model="openai/test",
        system_prompt="",
        vision=vision,
        internal_state=None,
        step_prompt="test trader step",
        sugar=sugar,
        spice=spice,
    )
    model.grid.place_agent(trader, pos)
    trader.memory = NoOpMemory()
    trader.act = Mock(return_value=None)
    return trader


def make_pair(*, proposer_pos, partner_pos, vision=1):
    """A proposer with MRS 1.0 and a partner with MRS 4.0, so the trade is accepted."""
    model = TradeTestModel()
    proposer = make_trader(model, proposer_pos, vision=vision, sugar=10, spice=10)
    partner = make_trader(model, partner_pos, vision=vision, sugar=5, spice=20)
    return proposer, partner


def test_trade_with_distant_trader_is_refused():
    proposer, partner = make_pair(proposer_pos=(1, 1), partner_pos=(4, 4))

    result = propose_trade(proposer, partner.unique_id, 2, 3)

    assert "not a neighbor" in result
    assert (proposer.sugar, proposer.spice) == (10, 10)
    assert (partner.sugar, partner.spice) == (5, 20)


def test_trade_with_neighbor_still_executes():
    proposer, partner = make_pair(proposer_pos=(1, 1), partner_pos=(1, 2))

    result = propose_trade(proposer, partner.unique_id, 2, 3)

    assert "traded" in result
    assert (proposer.sugar, proposer.spice) == (8, 13)
    assert (partner.sugar, partner.spice) == (7, 17)


def test_trader_just_inside_vision_range_can_trade():
    proposer, partner = make_pair(proposer_pos=(1, 1), partner_pos=(3, 3), vision=2)

    result = propose_trade(proposer, partner.unique_id, 2, 3)

    assert "traded" in result
