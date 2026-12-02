import asyncio
import json

import pytest

from breadfree.strategies.agent_strategy import AgentStrategy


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


class FixedDecisionApp:
    def __init__(self, decision, risk_view="中风险，建议仓位 0.5"):
        self.decision = decision
        self.risk_view = risk_view

    async def ainvoke(self, initial_state):
        return {
            **initial_state,
            "analyst_view": "建议买入",
            "risk_view": self.risk_view,
            "final_decision": self.decision,
        }


def make_strategy(decision, risk_view="中风险，建议仓位 0.5"):
    broker = RecordingBroker()
    strategy = AgentStrategy(broker)
    strategy.symbol = "000001"
    strategy.history = {"000001": [10.0] * 5}
    strategy.news_data = []
    strategy.app = FixedDecisionApp(decision, risk_view=risk_view)
    return strategy, broker


def run_decision(decision, risk_view="中风险，建议仓位 0.5"):
    strategy, broker = make_strategy(decision, risk_view=risk_view)
    bar = {"open": 10.0, "high": 10.5, "low": 9.8, "close": 10.0, "volume": 1000}
    asyncio.run(strategy._run_graph("2026-01-05", bar))
    return broker


def valid_decision(action="BUY", quantity_pct=0.5):
    return json.dumps(
        {
            "action": action,
            "quantity_pct": quantity_pct,
            "reason": "测试决策",
            "learning_note": "测试记录",
        },
        ensure_ascii=False,
    )


def test_valid_buy_decision_reaches_broker_with_board_lot_quantity():
    broker = run_decision(valid_decision())

    assert broker.orders == [("BUY", "2026-01-05", "000001", 10.0, 4900)]


@pytest.mark.parametrize("response", ["", "{not-json", "模型拒绝生成交易指令"])
def test_malformed_model_output_fails_closed_without_trade(response, capsys):
    broker = run_decision(response)

    assert broker.orders == []
    assert "Failed to parse JSON decision" in capsys.readouterr().out


@pytest.mark.xfail(reason="Known defect: quantity_pct is trusted without a 0..1 validation gate")
def test_out_of_range_position_ratio_is_rejected_before_broker_call():
    broker = run_decision(valid_decision(quantity_pct=1.5))

    assert broker.orders == []


@pytest.mark.xfail(reason="Known defect: the risk-manager conflict rule exists only in the prompt")
def test_risk_manager_sell_veto_prevents_buy():
    broker = run_decision(
        valid_decision(action="BUY", quantity_pct=0.5),
        risk_view="高风险，明确建议卖出",
    )

    assert broker.orders == []
