import pytest

from breadfree.engine.broker import Broker


@pytest.mark.xfail(
    strict=True,
    reason="Known defect: Broker accepts a negative price and mutates account state",
)
def test_broker_rejects_negative_price_without_mutating_account():
    broker = Broker()

    with pytest.raises(ValueError):
        broker.buy("2026-01-05", "000001", -10.0, 100)

    assert broker.transaction_history == []
    assert broker.cash == broker.initial_cash


@pytest.mark.xfail(
    strict=True,
    reason="Known defect: Broker accepts a negative quantity and mutates account state",
)
def test_broker_rejects_negative_quantity_without_mutating_account():
    broker = Broker()

    with pytest.raises(ValueError):
        broker.buy("2026-01-05", "000001", 10.0, -100)

    assert broker.transaction_history == []
    assert broker.cash == broker.initial_cash


@pytest.mark.xfail(
    strict=True,
    reason="Known defect: Broker has no idempotency key and records duplicate orders",
)
def test_duplicate_order_submission_is_idempotent():
    broker = Broker()

    broker.buy("2026-01-05", "000001", 10.0, 100)
    broker.buy("2026-01-05", "000001", 10.0, 100)

    assert len(broker.transaction_history) == 1
    assert broker.positions["000001"].quantity == 100
