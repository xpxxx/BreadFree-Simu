import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from breadfree.strategies import agent_strategy
from breadfree.utils import llm_client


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


@pytest.mark.parametrize(
    "external_error",
    [
        TimeoutError("request timed out"),
        ConnectionError("connection reset"),
        RuntimeError("429 Too Many Requests"),
    ],
    ids=["timeout", "connection_error", "rate_limit"],
)
def test_llm_adapter_converts_external_failure_to_empty_result(external_error):
    client = MagicMock()
    client.chat.completions.create.side_effect = external_error

    with patch.object(llm_client, "OpenAI", return_value=client):
        result = asyncio.run(
            llm_client.async_hunyuan_chat(query="test", prompt="system")
        )

    assert result == ("", 0)


def test_empty_final_response_fails_closed_without_broker_order(capsys):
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
            ("", 0),
        ]
    )

    with patch.object(agent_strategy, "async_hunyuan_chat", fake_llm):
        asyncio.run(strategy._run_graph("2026-01-05", bar))

    assert fake_llm.await_count == 3
    assert broker.orders == []
    assert "Failed to parse JSON decision" in capsys.readouterr().out


@pytest.mark.xfail(
    strict=True,
    reason="Known defect: an empty intermediate response does not stop later nodes",
)
def test_empty_analyst_response_stops_graph_before_risk_node():
    fake_llm = AsyncMock(
        side_effect=[
            ("", 0),
            ("风控结论：中风险", 8),
            (buy_decision(), 12),
        ]
    )
    graph = agent_strategy.build_graph()

    with patch.object(agent_strategy, "async_hunyuan_chat", fake_llm):
        asyncio.run(graph.ainvoke(graph_state()))

    assert fake_llm.await_count == 1


@pytest.mark.xfail(
    strict=True,
    reason="Known defect: LangGraph nodes have no configured transient-error retry policy",
)
def test_transient_timeout_is_retried_once_then_graph_completes():
    fake_llm = AsyncMock(
        side_effect=[
            TimeoutError("temporary timeout"),
            ("分析师结论：建议买入", 10),
            ("风控结论：中风险，建议仓位 0.5", 8),
            (buy_decision(), 12),
        ]
    )
    graph = agent_strategy.build_graph()

    with patch.object(agent_strategy, "async_hunyuan_chat", fake_llm):
        result = asyncio.run(graph.ainvoke(graph_state()))

    assert fake_llm.await_count == 4
    assert json.loads(result["final_decision"])["action"] == "BUY"


@pytest.mark.xfail(
    strict=True,
    reason="Known defect: logs do not carry Trace ID as structured context",
)
def test_node_log_contains_structured_trace_id():
    state = graph_state()
    state["trace_id"] = "trace-123"
    fake_llm = AsyncMock(return_value=("分析师结论", 10))

    with (
        patch.object(agent_strategy, "async_hunyuan_chat", fake_llm),
        patch.object(agent_strategy.logger, "info") as log_info,
    ):
        asyncio.run(agent_strategy.market_analyst_node(state))

    assert log_info.call_args.kwargs["extra"]["trace_id"] == "trace-123"
