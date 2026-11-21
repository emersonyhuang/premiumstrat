"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import pytest

from execution.earnings_state_recovery import rebuild_paper_state_earnings
from execution.order_router import PaperEngine
from gateway.moomoo_client import MoomooClient
from journal.trade_logger import TradeLogger
from strategies.earnings_premium import EarningsPremiumStrategy, StubEarningsCalendarProvider


@pytest.fixture
def logger(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    yield tl
    tl.close()


def _engine_and_strategy(logger):
    client = MoomooClient(mode="paper")  # never actually connects in these tests
    engine = PaperEngine(client, logger, starting_net_liq=1_000_000.0, sleep_fn=lambda *_: None)
    strategy = EarningsPremiumStrategy(data_source=None, calendar_provider=StubEarningsCalendarProvider())
    return engine, strategy


def _straddle_legs():
    return [
        {"call_put": "CALL", "side": "SHORT", "strike": 100.0, "qty": 3},
        {"call_put": "PUT", "side": "SHORT", "strike": 100.0, "qty": 3},
    ]


def _record_earnings_entry(logger, trade_id, ticker="AAPL", credit_received=900.0, bpr=6000.0,
                            legs=True, exit_ts=None, realized_pnl=None, mode="paper",
                            baseline_iv=0.35, implied_move_pct=0.06, entry_underlying_price=100.0,
                            expiration="2025-01-08"):
    logger.record_entry(
        trade_id=trade_id, strategy="earnings_premium", underlying=ticker, structure="short_straddle",
        entry_ts="2025-01-07T00:00:00", expiration=expiration, strikes=[100, 100],
        entry_iv=0.55, entry_delta=0.5, credit_received=credit_received, mode=mode,
        bpr=bpr, legs=_straddle_legs() if legs else None,
        baseline_iv=baseline_iv, implied_move_pct=implied_move_pct,
        entry_underlying_price=entry_underlying_price,
    )
    if exit_ts is not None:
        logger.record_exit(trade_id=trade_id, exit_ts=exit_ts, exit_price=0.0, exit_reason="breach_exit", realized_pnl=realized_pnl)


def test_rebuild_on_empty_journal_leaves_starting_net_liq_and_no_positions(logger):
    engine, strategy = _engine_and_strategy(logger)
    summary = rebuild_paper_state_earnings(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert summary.net_liq == pytest.approx(1_000_000.0)
    assert summary.positions_recovered == 0
    assert engine.portfolio_open_bpr == pytest.approx(0.0)
    assert strategy.open_positions == {}
    assert strategy.cumulative_trade_count == 0


def test_rebuild_adds_realized_pnl_from_closed_trades_to_net_liq_and_profit_tracker(logger):
    _record_earnings_entry(logger, "closed1", ticker="AAPL", exit_ts="2025-01-08T00:00:00", realized_pnl=650.0)

    engine, strategy = _engine_and_strategy(logger)
    summary = rebuild_paper_state_earnings(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert summary.net_liq == pytest.approx(1_000_650.0)
    assert summary.positions_recovered == 0  # closed trade, nothing to reopen
    assert strategy.cumulative_realized_pnl_by_ticker["AAPL"] == pytest.approx(650.0)
    assert strategy.cumulative_realized_pnl_total == pytest.approx(650.0)
    # closed trades still count toward cumulative BPR/trade-count -- concentration
    # caps must see this ticker's full deployed-capital history, not just what's live
    assert strategy.cumulative_bpr_by_ticker["AAPL"] == pytest.approx(6000.0)
    assert strategy.cumulative_trade_count == 1


def test_rebuild_restores_open_position_bpr_and_earnings_position_state(logger):
    _record_earnings_entry(logger, "open1", ticker="AAPL", credit_received=900.0, bpr=6000.0)

    engine, strategy = _engine_and_strategy(logger)
    summary = rebuild_paper_state_earnings(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert summary.positions_recovered == 1
    assert summary.tickers_recovered == ["AAPL"]
    assert engine.portfolio_open_bpr == pytest.approx(6000.0)
    assert engine.bpr_by_ticker["AAPL"] == pytest.approx(6000.0)
    assert "open1" in engine.open_positions

    position = strategy.open_positions["AAPL"]
    assert position.trade_id == "open1"
    assert position.baseline_iv == pytest.approx(0.35)
    assert position.implied_move_pct == pytest.approx(0.06)
    assert position.entry_underlying_price == pytest.approx(100.0)
    assert position.expiration.isoformat() == "2025-01-08"
    assert position.entry_date.isoformat() == "2025-01-07"
    assert len(position.proposal.legs) == 2
    assert {leg.strike for leg in position.proposal.legs} == {100.0}

    # cumulative concentration trackers must also see this still-open trade
    assert strategy.cumulative_bpr_by_ticker["AAPL"] == pytest.approx(6000.0)
    assert strategy.cumulative_bpr_total == pytest.approx(6000.0)
    assert strategy.cumulative_trade_count == 1


def test_rebuild_uses_credit_based_risk_proxy_for_short_straddle(logger):
    import config

    _record_earnings_entry(logger, "open1", credit_received=900.0, bpr=6000.0)

    engine, strategy = _engine_and_strategy(logger)
    rebuild_paper_state_earnings(engine, strategy, logger, starting_net_liq=1_000_000.0)

    expected_risk = 900.0 * (config.STOP_LOSS_MULTIPLE_OF_CREDIT - 1.0)
    assert engine.open_positions["open1"].risk == pytest.approx(expected_risk)


def test_rebuild_skips_rows_missing_legs_json(logger):
    _record_earnings_entry(logger, "legacy1", legs=False)

    engine, strategy = _engine_and_strategy(logger)
    summary = rebuild_paper_state_earnings(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert summary.positions_recovered == 0
    assert summary.positions_skipped_incomplete == 1
    assert strategy.open_positions == {}
    # engine-level bookkeeping isn't touched either -- a proposal can't be
    # faithfully reconstructed without legs_json
    assert engine.portfolio_open_bpr == pytest.approx(0.0)


def test_rebuild_skips_rows_missing_earnings_specific_columns(logger):
    # A row written before the baseline_iv/implied_move_pct/entry_underlying_price
    # migration (or an ETF-premium row, which never sets these) has legs_json
    # but not the earnings-specific fields -- must be skipped, not guessed at.
    logger.record_entry(
        trade_id="pre_migration1", strategy="earnings_premium", underlying="AAPL", structure="short_straddle",
        entry_ts="2025-01-07T00:00:00", expiration="2025-01-08", strikes=[100, 100],
        entry_iv=0.55, entry_delta=0.5, credit_received=900.0, mode="paper",
        bpr=6000.0, legs=_straddle_legs(),
    )

    engine, strategy = _engine_and_strategy(logger)
    summary = rebuild_paper_state_earnings(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert summary.positions_recovered == 0
    assert summary.positions_skipped_incomplete == 1
    assert strategy.open_positions == {}
    # engine-level BPR bookkeeping still recovers though -- legs_json alone is
    # enough for adopt_open_position, independent of the earnings-specific fields
    assert engine.portfolio_open_bpr == pytest.approx(6000.0)


def test_rebuild_ignores_backtest_mode_trades(logger):
    _record_earnings_entry(logger, "bt1", mode="backtest")

    engine, strategy = _engine_and_strategy(logger)
    summary = rebuild_paper_state_earnings(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert summary.positions_recovered == 0
    assert engine.portfolio_open_bpr == pytest.approx(0.0)
    assert strategy.cumulative_trade_count == 0


def test_rebuild_aggregates_cumulative_bpr_across_multiple_tickers(logger):
    _record_earnings_entry(logger, "closed_aapl", ticker="AAPL", bpr=4000.0, exit_ts="2025-01-08T00:00:00", realized_pnl=-200.0)
    _record_earnings_entry(logger, "open_msft", ticker="MSFT", bpr=5000.0)

    engine, strategy = _engine_and_strategy(logger)
    summary = rebuild_paper_state_earnings(engine, strategy, logger, starting_net_liq=1_000_000.0)

    assert summary.positions_recovered == 1
    assert strategy.cumulative_bpr_total == pytest.approx(9000.0)
    assert strategy.cumulative_bpr_by_ticker == {"AAPL": pytest.approx(4000.0), "MSFT": pytest.approx(5000.0)}
    assert strategy.cumulative_trade_count == 2
    assert strategy.cumulative_realized_pnl_by_ticker["AAPL"] == pytest.approx(-200.0)
    assert "MSFT" not in strategy.cumulative_realized_pnl_by_ticker  # still open, no realized pnl yet
