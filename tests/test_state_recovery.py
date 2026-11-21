"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import pytest

import config
from execution.order_router import PaperEngine
from execution.state_recovery import rebuild_paper_state
from gateway.moomoo_client import MoomooClient
from journal.trade_logger import TradeLogger
from strategies.etf_premium import EtfPremiumStrategy


@pytest.fixture
def logger(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    yield tl
    tl.close()


@pytest.fixture(autouse=True)
def small_basket(monkeypatch):
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY", "QQQ"])


def _engine_and_strategy(logger):
    client = MoomooClient(mode="paper")  # never actually connects in these tests
    engine = PaperEngine(client, logger, starting_net_liq=1_000_000.0, sleep_fn=lambda *_: None)
    strategy = EtfPremiumStrategy(data_source=None)
    return engine, strategy


def _strangle_legs():
    return [
        {"call_put": "CALL", "side": "SHORT", "strike": 520.0, "qty": 2},
        {"call_put": "PUT", "side": "SHORT", "strike": 480.0, "qty": 2},
    ]


def test_rebuild_on_empty_journal_leaves_starting_net_liq_and_no_positions(logger):
    engine, strategy = _engine_and_strategy(logger)
    summary = rebuild_paper_state(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert summary.net_liq == pytest.approx(1_000_000.0)
    assert summary.positions_recovered == 0
    assert engine.portfolio_open_bpr == pytest.approx(0.0)
    assert not strategy.state["SPY"].has_open_position


def test_rebuild_adds_realized_pnl_from_closed_trades_to_net_liq(logger):
    logger.record_entry(
        trade_id="closed1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[480, 520],
        entry_iv=0.2, entry_delta=0.2, credit_received=800.0, mode="paper",
        legs=_strangle_legs(),
    )
    logger.record_exit(trade_id="closed1", exit_ts="2025-01-08T00:00:00", exit_price=0.0, exit_reason="expired", realized_pnl=750.0)

    engine, strategy = _engine_and_strategy(logger)
    summary = rebuild_paper_state(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert summary.net_liq == pytest.approx(1_000_750.0)
    assert summary.positions_recovered == 0  # this trade is closed, nothing to reopen


def test_rebuild_restores_open_position_bpr_and_strategy_state(logger):
    logger.record_entry(
        trade_id="open1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[480, 520],
        entry_iv=0.2, entry_delta=0.2, credit_received=800.0, mode="paper",
        bpr=5000.0, size_multiplier=1.5, legs=_strangle_legs(),
    )

    engine, strategy = _engine_and_strategy(logger)
    summary = rebuild_paper_state(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert summary.positions_recovered == 1
    assert summary.tickers_recovered == ["SPY"]
    assert engine.portfolio_open_bpr == pytest.approx(5000.0)
    assert engine.bpr_by_ticker["SPY"] == pytest.approx(5000.0)
    assert "open1" in engine.open_positions

    state = strategy.state["SPY"]
    assert state.open_trade_ids == ["open1"]
    assert state.has_open_position
    assert state.expiration.isoformat() == "2025-01-08"
    proposal = state.proposals[0]
    assert proposal.credit_received == pytest.approx(800.0)
    assert len(proposal.legs) == 2
    assert {leg.strike for leg in proposal.legs} == {480.0, 520.0}


def test_rebuild_uses_bpr_as_risk_proxy_for_iron_condor(logger):
    logger.record_entry(
        trade_id="ic1", strategy="etf_premium", underlying="SPY", structure="iron_condor",
        entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[480, 520, 460, 540],
        entry_iv=0.2, entry_delta=0.2, credit_received=200.0, mode="paper",
        bpr=1800.0, legs=[
            {"call_put": "CALL", "side": "SHORT", "strike": 520.0, "qty": 1},
            {"call_put": "PUT", "side": "SHORT", "strike": 480.0, "qty": 1},
            {"call_put": "CALL", "side": "LONG", "strike": 540.0, "qty": 1},
            {"call_put": "PUT", "side": "LONG", "strike": 460.0, "qty": 1},
        ],
    )

    engine, strategy = _engine_and_strategy(logger)
    rebuild_paper_state(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert engine.open_positions["ic1"].risk == pytest.approx(1800.0)  # bpr itself, not a stop-loss-derived figure


def test_rebuild_skips_rows_with_no_legs_json_but_does_not_crash(logger):
    # simulates a row written by a caller that only ever passed `strikes` (pre-migration)
    logger.record_entry(
        trade_id="legacy1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[480, 520],
        entry_iv=0.2, entry_delta=0.2, credit_received=800.0, mode="paper",
    )

    engine, strategy = _engine_and_strategy(logger)
    summary = rebuild_paper_state(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert summary.positions_recovered == 0
    assert summary.positions_skipped_no_legs == 1
    assert not strategy.state["SPY"].has_open_position


def test_rebuild_creates_state_entry_for_ticker_no_longer_in_basket(logger):
    logger.record_entry(
        trade_id="dropped1", strategy="etf_premium", underlying="HACK", structure="short_strangle",
        entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[480, 520],
        entry_iv=0.2, entry_delta=0.2, credit_received=800.0, mode="paper",
        bpr=3000.0, legs=_strangle_legs(),
    )

    engine, strategy = _engine_and_strategy(logger)  # ETF_BASKET is ["SPY", "QQQ"] -- HACK not in it
    summary = rebuild_paper_state(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert summary.positions_recovered == 1
    assert "HACK" in strategy.state
    assert strategy.state["HACK"].has_open_position


def test_rebuild_ignores_backtest_mode_trades(logger):
    logger.record_entry(
        trade_id="bt1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[480, 520],
        entry_iv=0.2, entry_delta=0.2, credit_received=800.0, mode="backtest",
        bpr=5000.0, legs=_strangle_legs(), run_id="run1",
    )

    engine, strategy = _engine_and_strategy(logger)
    summary = rebuild_paper_state(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert summary.positions_recovered == 0
    assert engine.portfolio_open_bpr == pytest.approx(0.0)
