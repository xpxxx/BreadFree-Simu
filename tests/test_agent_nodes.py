import asyncio
from unittest.mock import AsyncMock, patch

from breadfree.strategies import agent_strategy


def run(coro):
    return asyncio.run(coro)


def base_state():
    return agent_strategy.AgentState(
        date="2026-01-05",
        market_data="close=10.00, volatility=5%",
        account_status="cash=100000, positions={}",
        analyst_view="建议买入：政策支持",
        risk_view="中风险，建议仓位 0.5",
        final_decision="",
    )


def test_market_analyst_receives_date_and_market_data():
    fake_llm = AsyncMock(return_value=("分析师结论", 12))

    with patch.object(agent_strategy, "async_hunyuan_chat", fake_llm):
        result = run(agent_strategy.market_analyst_node(base_state()))

    assert result == {"analyst_view": "分析师结论"}
    call = fake_llm.await_args.kwargs
    assert "2026-01-05" in call["query"]
    assert "close=10.00" in call["query"]
    assert call["prompt"] == agent_strategy.ANALYST_PROMPT


def test_risk_manager_receives_account_and_analyst_context():
    fake_llm = AsyncMock(return_value=("风险经理结论", 8))

    with patch.object(agent_strategy, "async_hunyuan_chat", fake_llm):
        result = run(agent_strategy.risk_manager_node(base_state()))

    assert result == {"risk_view": "风险经理结论"}
    query = fake_llm.await_args.kwargs["query"]
    assert "cash=100000" in query
    assert "建议买入：政策支持" in query


def test_fund_manager_removes_json_markdown_fence():
    response = '''```json
{"action":"HOLD","quantity_pct":0,"reason":"风险优先","learning_note":"记录"}
```'''
    fake_llm = AsyncMock(return_value=(response, 20))

    with patch.object(agent_strategy, "async_hunyuan_chat", fake_llm):
        result = run(agent_strategy.fund_manager_node(base_state()))

    assert result["final_decision"].startswith('{"action":"HOLD"')
    assert "```" not in result["final_decision"]
