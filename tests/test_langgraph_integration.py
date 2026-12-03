import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from breadfree.strategies import agent_strategy


class RecordingBroker:
    def __init__(self):
        self.cash = 100_000.0
        self.commission_rate = 0.0003
        self.positions = {}
        self.orders = []

    def buy(self, date, symbol, price, quantity):
        self.orders.append(("BUY", date, symbol, price, quantity))
        return True

    def sell(self, date, symbol, price, quantity):
        self.orders.append(("SELL", date, symbol, price, quantity))
        return True


def graph_state():
    return agent_strategy.AgentState(
        date="2026-01-05",
        market_data="close=10.00, volatility=5%",
        account_status="cash=100000, positions={}",
        analyst_view="",
        risk_view="",
        final_decision="",
    )


def buy_decision():
    return json.dumps(
        {
            "action": "BUY",
            "quantity_pct": 0.5,
            "reason": "趋势向上且风险可控",
            "learning_note": "记录本次测试决策",
        },
        ensure_ascii=False,
    )


def test_compiled_graph_runs_nodes_in_order_and_propagates_state():
    fake_llm = AsyncMock(
        side_effect=[
            ("分析师结论：建议买入", 10),
            ("风控结论：中风险，建议仓位 0.5", 8),
            (buy_decision(), 12),
        ]
    )
    graph = agent_strategy.build_graph()

    with patch.object(agent_strategy, "async_hunyuan_chat", fake_llm):
        result = asyncio.run(graph.ainvoke(graph_state()))

    assert fake_llm.await_count == 3
    assert result["analyst_view"] == "分析师结论：建议买入"
    assert result["risk_view"] == "风控结论：中风险，建议仓位 0.5"
    assert json.loads(result["final_decision"])["action"] == "BUY"

    analyst_call, risk_call, fund_call = fake_llm.await_args_list
    assert "close=10.00" in analyst_call.kwargs["query"]
    assert analyst_call.kwargs["prompt"] == agent_strategy.ANALYST_PROMPT

    assert "分析师结论：建议买入" in risk_call.kwargs["query"]
    assert "cash=100000" in risk_call.kwargs["query"]
    assert risk_call.kwargs["prompt"] == agent_strategy.RISK_MANAGER_PROMPT

    assert "分析师结论：建议买入" in fund_call.kwargs["query"]
    assert "风控结论：中风险，建议仓位 0.5" in fund_call.kwargs["query"]
    assert fund_call.kwargs["prompt"] == agent_strategy.FUND_MANAGER_PROMPT


def test_real_graph_result_reaches_strategy_trading_logic():
    broker = RecordingBroker()
    strategy = agent_strategy.AgentStrategy(broker)
    strategy.symbol = "000001"
    strategy.history = {"000001": [10.0] * 5}
    strategy.news_data = []
    bar = {
        "open": 10.0,
        "high": 10.5,
        "low": 9.8,
        "close": 10.0,
        "volume": 1000,
    }
    fake_llm = AsyncMock(
        side_effect=[
            ("分析师结论：建议买入", 10),
            ("风控结论：中风险，建议仓位 0.5", 8),
            (buy_decision(), 12),
        ]
    )

    with patch.object(agent_strategy, "async_hunyuan_chat", fake_llm):
        asyncio.run(strategy._run_graph("2026-01-05", bar))

    assert fake_llm.await_count == 3
    assert broker.orders == [("BUY", "2026-01-05", "000001", 10.0, 4900)]


def test_graph_stops_when_an_intermediate_node_fails():
    fake_llm = AsyncMock(
        side_effect=[
            ("分析师结论：建议买入", 10),
            TimeoutError("risk manager timed out"),
            (buy_decision(), 12),
        ]
    )
    graph = agent_strategy.build_graph()

    with patch.object(agent_strategy, "async_hunyuan_chat", fake_llm):
        with pytest.raises(TimeoutError, match="risk manager timed out"):
            asyncio.run(graph.ainvoke(graph_state()))

    assert fake_llm.await_count == 2
