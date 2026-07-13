"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import config
import pytest

from backtest.engine import BacktestEngine
from journal.trade_logger import TradeLogger
from risk.bankroll import Leg, TradeProposal


@pytest.fixture
def logger(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    yield tl
    tl.close()


class DummyDataSource:
    chain_source_counts = {"MODELED": 3, "HISTORICAL": 1}


def _cheap_proposal(trade_id="t1"):
    legs = [Leg(call_put="CALL", side="SHORT", strike=520.0, qty=1), Leg(call_put="PUT", side="SHORT", strike=480.0, qty=1)]
    return TradeProposal(
        trade_id=trade_id, strategy="etf_premium", underlying="SPY", structure="short_strangle",
        underlying_price=500.0, legs=legs, credit_received=800.0, stdev_move=5.0,  # tiny stress -> ~0 risk
    )


def _expensive_proposal(trade_id="t1"):
    legs = [Leg(call_put="CALL", side="SHORT", strike=520.0, qty=1), Leg(call_put="PUT", side="SHORT", strike=480.0, qty=1)]
    return TradeProposal(
        trade_id=trade_id, strategy="etf_premium", underlying="SPY", structure="short_strangle",
        underlying_price=500.0, legs=legs, credit_received=1.0, stdev_move=15.0,  # big stress, tiny credit -> big risk
    )


def test_fill_leg_applies_simulated_slippage(logger):
    engine = BacktestEngine(DummyDataSource(), logger, starting_net_liq=1_000_000.0)
    sell_price = engine.fill_leg(10.0, "SELL")
    assert sell_price < 10.0


def test_enter_trade_approved_updates_journal_and_portfolio_risk(logger):
    engine = BacktestEngine(DummyDataSource(), logger, starting_net_liq=1_000_000.0)
    trade_id = engine.enter_trade(_cheap_proposal(), entry_ts="2025-01-01T00:00:00", strategy_name="etf_premium", expiration="2025-01-08", entry_iv=0.18, entry_delta=0.20)

    assert trade_id == "t1"
    assert "t1" in engine.open_positions
    assert engine.portfolio_open_risk >= 0.0

    trades = logger.get_trades(mode="backtest")
    assert len(trades) == 1
    assert trades.iloc[0]["exit_ts"] is None
    assert trades.iloc[0]["size_multiplier"] == pytest.approx(1.0)


def test_enter_trade_persists_proposal_size_multiplier(logger):
    engine = BacktestEngine(DummyDataSource(), logger, starting_net_liq=1_000_000.0)
    proposal = _cheap_proposal()
    proposal.size_multiplier = 2.0
    engine.enter_trade(proposal, entry_ts="2025-01-01T00:00:00", strategy_name="etf_premium")

    trades = logger.get_trades(mode="backtest")
    assert trades.iloc[0]["size_multiplier"] == pytest.approx(2.0)


def test_enter_trade_rejected_by_bankroll_not_booked(logger):
    engine = BacktestEngine(DummyDataSource(), logger, starting_net_liq=1_000.0)  # tiny net_liq forces rejection
    trade_id = engine.enter_trade(_expensive_proposal(), entry_ts="2025-01-01T00:00:00", strategy_name="etf_premium")

    assert trade_id is None
    assert "t1" not in engine.open_positions
    assert logger.get_trades(mode="backtest").empty
    # the rejection itself must still be logged (auditability)
    decisions = logger.get_decisions()
    assert decisions.iloc[0]["outcome"].startswith("rejected")


def test_exit_trade_updates_net_liq_and_clears_open_position(logger):
    engine = BacktestEngine(DummyDataSource(), logger, starting_net_liq=1_000_000.0)
    engine.enter_trade(_cheap_proposal(), entry_ts="2025-01-01T00:00:00", strategy_name="etf_premium")
    engine.exit_trade("t1", exit_ts="2025-01-08T00:00:00", exit_price=50.0, exit_reason="expired", realized_pnl=750.0)

    assert "t1" not in engine.open_positions
    assert engine.net_liq == pytest.approx(1_000_750.0)
    assert engine.realized_pnl_history == [("2025-01-08T00:00:00", 750.0)]

    trades = logger.get_trades(mode="backtest")
    assert trades.iloc[0]["exit_reason"] == "expired"
    assert trades.iloc[0]["realized_pnl"] == 750.0


def test_run_calls_on_bar_for_every_trading_day(logger):
    engine = BacktestEngine(DummyDataSource(), logger, starting_net_liq=1_000_000.0)
    seen = []

    class RecordingStrategy:
        def on_bar(self, eng, as_of_date):
            seen.append(as_of_date)

    days = ["2025-01-01", "2025-01-02", "2025-01-03"]
    summary = engine.run(RecordingStrategy(), days)

    assert seen == days
    assert summary["stopped_early"] is False
    assert summary["chain_source_counts"] == {"MODELED": 3, "HISTORICAL": 1}


def test_run_stops_cleanly_when_stop_sentinel_present(logger, tmp_path, monkeypatch):
    stop_path = tmp_path / "STOP"
    stop_path.write_text("")
    monkeypatch.setattr(config, "STOP_SENTINEL_PATH", str(stop_path))

    engine = BacktestEngine(DummyDataSource(), logger, starting_net_liq=1_000_000.0)
    seen = []

    class RecordingStrategy:
        def on_bar(self, eng, as_of_date):
            seen.append(as_of_date)

    summary = engine.run(RecordingStrategy(), ["2025-01-01", "2025-01-02"])

    assert seen == []  # STOP was present before the first bar
    assert summary["stopped_early"] is True


def test_summary_reports_net_liq_and_trade_counts(logger):
    engine = BacktestEngine(DummyDataSource(), logger, starting_net_liq=500_000.0)
    engine.enter_trade(_cheap_proposal("a"), entry_ts="2025-01-01T00:00:00", strategy_name="etf_premium")
    engine.enter_trade(_cheap_proposal("b"), entry_ts="2025-01-01T00:00:00", strategy_name="etf_premium")
    engine.exit_trade("a", exit_ts="2025-01-08T00:00:00", exit_price=10.0, exit_reason="expired", realized_pnl=100.0)

    summary = engine.summary()
    assert summary["starting_net_liq"] == 500_000.0
    assert summary["ending_net_liq"] == pytest.approx(500_100.0)
    assert summary["open_positions"] == 1
    assert summary["closed_trades"] == 1
