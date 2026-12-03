from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from breadfree.data import data_fetcher
from breadfree.data.database import DatabaseManager
from breadfree.engine import backtest_engine
from breadfree.engine.broker import Broker
from breadfree.strategies.benchmark_strategy import BenchmarkStrategy


def market_data_frame():
    frame = pd.DataFrame(
        {
            "open": [10.0, 10.5, 11.5],
            "high": [10.5, 11.5, 12.5],
            "low": [9.8, 10.2, 11.2],
            "close": [10.0, 11.0, 12.0],
            "volume": [1_000.0, 1_200.0, 1_500.0],
            "amount": [10_000.0, 13_200.0, 18_000.0],
        },
        index=pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]),
    )
    frame.index.name = "date"
    return frame


def test_real_broker_buy_sell_updates_cash_positions_and_trade_history():
    broker = Broker(initial_cash=100_000.0, commission_rate=0.0003)

    assert broker.buy("2026-01-05", "000001", 10.0, 100) is True
    assert broker.positions["000001"].quantity == 100
    assert broker.positions["000001"].avg_price == pytest.approx(10.0)
    assert broker.cash == pytest.approx(98_999.7)
    assert broker.transaction_history[0]["action"] == "BUY"
    assert broker.transaction_history[0]["commission"] == pytest.approx(0.3)

    assert broker.sell("2026-01-06", "000001", 11.0, 100) is True
    assert "000001" not in broker.positions
    assert broker.cash == pytest.approx(100_099.37)
    assert [trade["action"] for trade in broker.transaction_history] == [
        "BUY",
        "SELL",
    ]
    assert broker.closed_trades[0]["pnl"] == pytest.approx(99.67)


def test_real_broker_rejects_order_when_cash_is_insufficient():
    broker = Broker(initial_cash=500.0)

    assert broker.buy("2026-01-05", "000001", 10.0, 100) is False

    assert broker.cash == 500.0
    assert broker.positions == {}
    assert broker.transaction_history == []


def test_daily_market_data_round_trips_through_real_sqlite_database(tmp_path):
    database_path = tmp_path / "market-data.db"
    manager = DatabaseManager(db_path=str(database_path))
    source = market_data_frame()

    manager.store_daily_data("000001", source)
    manager.store_daily_data("000001", source)

    loaded = manager.get_daily_data("000001")
    filtered = manager.get_daily_data(
        "000001", start_date="2026-01-06", end_date="2026-01-07"
    )

    assert len(loaded) == 3
    assert loaded["symbol"].tolist() == ["000001"] * 3
    assert loaded["close"].tolist() == [10.0, 11.0, 12.0]
    assert len(filtered) == 2
    assert filtered["close"].tolist() == [11.0, 12.0]
    manager.engine.dispose()


@pytest.mark.xfail(
    strict=True,
    reason="Known dependency gap: the locked AkShare package does not expose stock_zh_a_hist",
)
def test_configured_akshare_stock_endpoint_is_available():
    assert callable(getattr(data_fetcher.ak, "stock_zh_a_hist", None))


def test_akshare_response_is_normalized_and_then_loaded_from_cache(tmp_path):
    raw_response = pd.DataFrame(
        {
            "日期": ["2026-01-05", "2026-01-06"],
            "开盘": [10.0, 10.5],
            "收盘": [10.2, 10.8],
            "最高": [10.4, 11.0],
            "最低": [9.9, 10.3],
            "成交量": [1_000, 1_200],
            "成交额": [10_200, 12_960],
            "振幅": [5.0, 6.0],
            "涨跌幅": [2.0, 5.88],
            "涨跌额": [0.2, 0.6],
            "换手率": [1.0, 1.2],
        }
    )
    fetcher = data_fetcher.DataFetcher(data_dir=str(tmp_path))

    with patch.object(
        data_fetcher.ak,
        "stock_zh_a_hist",
        return_value=raw_response,
        create=True,
    ) as remote_call:
        first_result = fetcher.fetch_a_stock_daily(
            "000001", "20260105", "20260106"
        )

    assert remote_call.call_count == 1
    assert isinstance(first_result.index, pd.DatetimeIndex)
    assert first_result.index.name == "date"
    assert first_result["close"].tolist() == [10.2, 10.8]
    assert (tmp_path / "000001_20260105_20260106.csv").exists()

    with patch.object(
        data_fetcher.ak,
        "stock_zh_a_hist",
        side_effect=AssertionError("cache hit must not call AkShare"),
        create=True,
    ) as remote_call:
        cached_result = fetcher.fetch_a_stock_daily(
            "000001", "20260105", "20260106"
        )

    remote_call.assert_not_called()
    pd.testing.assert_frame_equal(cached_result, first_result, check_dtype=False)


def test_backtest_engine_uses_real_broker_with_database_market_data():
    fake_database = MagicMock()
    fake_database.get_daily_data.return_value = market_data_frame()

    with patch.object(backtest_engine, "get_db_manager", return_value=fake_database):
        engine = backtest_engine.BacktestEngine(
            strategy_cls=BenchmarkStrategy,
            symbols="000001",
            start_date="20260105",
            end_date="20260107",
            initial_cash=100_000.0,
        )
        with patch.object(engine.data_fetcher, "fetch_a_stock_daily") as fallback:
            engine.run()

    fallback.assert_not_called()
    fake_database.get_daily_data.assert_called_once_with(
        "000001", "20251106", "20260107"
    )
    assert isinstance(engine.broker, Broker)
    assert len(engine.broker.transaction_history) == 1
    assert engine.broker.transaction_history[0]["action"] == "BUY"
    assert engine.broker.transaction_history[0]["quantity"] == 9_900
    assert len(engine.broker.equity_curve) == 3
    assert engine.broker.equity_curve[-1]["equity"] == pytest.approx(119_770.3)
