"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

All gateway calls are exercised against fakes/mocks — nothing in this test module
makes a real OpenD connection or places a real order.
"""
import pytest

import config
from gateway.moomoo_client import GatewayError, MoomooClient
from journal.trade_logger import TradeLogger
from risk.bankroll import Leg, TradeProposal
from execution.order_router import OpenPaperPosition, PaperEngine, StopRequested


@pytest.fixture
def logger(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    yield tl
    tl.close()


class FakeQuoteCtx:
    def __init__(self, host=None, port=None):
        pass

    def close(self):
        pass


class ScriptedTradeCtx:
    """order_status returned per successive place_order() call, in order; defaults to SUBMITTED (unfilled)."""

    fill_schedule: list[str] = []

    def __init__(self, filter_trdmarket=None, host=None, port=None):
        self.orders = {}
        self.placed = []
        self.cancelled = []

    def unlock_trade(self, password_md5=None, is_unlock=True):
        import moomoo

        return moomoo.RET_OK, "unlocked"

    def place_order(self, price, qty, code, trd_side, order_type, trd_env):
        import moomoo

        idx = len(self.placed)
        order_id = f"ord-{idx + 1}"
        status = self.fill_schedule[idx] if idx < len(self.fill_schedule) else "SUBMITTED"
        self.orders[order_id] = {"order_id": order_id, "order_status": status, "code": code}
        self.placed.append((order_id, price, trd_side))
        return moomoo.RET_OK, order_id

    def order_list_query(self, code, status_filter_list, trd_env):
        import moomoo

        return moomoo.RET_OK, list(self.orders.values())

    def modify_order(self, modify_order_op, order_id, qty, price, trd_env):
        import moomoo

        self.cancelled.append(order_id)
        if order_id in self.orders:
            self.orders[order_id]["order_status"] = "CANCELLED_ALL"
        return moomoo.RET_OK, "cancelled"

    def close(self):
        pass


@pytest.fixture(autouse=True)
def patch_moomoo(monkeypatch):
    import moomoo

    ScriptedTradeCtx.fill_schedule = []
    monkeypatch.setattr(moomoo, "OpenQuoteContext", FakeQuoteCtx)
    monkeypatch.setattr(moomoo, "OpenSecTradeContext", ScriptedTradeCtx)
    monkeypatch.setenv("MOOMOO_UNLOCK_PWD_MD5", "deadbeef")
    yield


def _paper_engine(logger, net_liq=1_000_000.0):
    client = MoomooClient(mode="paper")
    return PaperEngine(client, logger, starting_net_liq=net_liq, sleep_fn=lambda *_: None)


def _strangle_legs():
    return [Leg(call_put="CALL", side="SHORT", strike=520.0, qty=1), Leg(call_put="PUT", side="SHORT", strike=480.0, qty=1)]


# -- fill_leg -----------------------------------------------------------------------


def test_fill_leg_without_code_returns_midpoint_only_no_order_placed(logger):
    engine = _paper_engine(logger)
    price = engine.fill_leg(10.0, "SELL")
    assert price == 10.0
    assert engine.client._trade_ctx is None  # never even connected to trade


def test_fill_leg_fills_on_first_attempt(logger):
    ScriptedTradeCtx.fill_schedule = ["FILLED_ALL"]
    engine = _paper_engine(logger)
    price = engine.fill_leg(10.0, "SELL", code="US.SPY250718C00520000", qty=1)
    assert price == 10.0
    assert len(engine.client._trade_ctx.placed) == 1
    assert engine.client._trade_ctx.cancelled == []


def test_fill_leg_reprices_after_timeout_then_fills(logger):
    ScriptedTradeCtx.fill_schedule = ["SUBMITTED", "FILLED_ALL"]
    engine = _paper_engine(logger)
    price = engine.fill_leg(10.0, "SELL", code="US.SPY250718C00520000", qty=1)

    trade_ctx = engine.client._trade_ctx
    assert len(trade_ctx.placed) == 2
    assert trade_ctx.cancelled == ["ord-1"]  # first unfilled attempt was cancelled
    assert price == trade_ctx.placed[1][1]  # filled at the second (repriced) price
    assert price != 10.0  # SELL reprices down from the initial mid


def test_fill_leg_never_filled_raises_and_logs_unfilled(logger):
    ScriptedTradeCtx.fill_schedule = []  # every attempt stays SUBMITTED
    engine = _paper_engine(logger)

    with pytest.raises(GatewayError):
        engine.fill_leg(10.0, "SELL", code="US.SPY250718C00520000", qty=1)

    trade_ctx = engine.client._trade_ctx
    assert len(trade_ctx.placed) == 1 + config.MAX_REPRICE_ATTEMPTS
    assert len(trade_ctx.cancelled) == 1 + config.MAX_REPRICE_ATTEMPTS

    decisions = logger.get_decisions()
    assert decisions.iloc[0]["decision_type"] == "order_unfilled"
    assert decisions.iloc[0]["outcome"] == "cancelled:unfilled"


def test_fill_leg_auto_unlocks_trade_before_first_order(logger):
    ScriptedTradeCtx.fill_schedule = ["FILLED_ALL"]
    engine = _paper_engine(logger)
    assert engine.client.is_unlocked is False
    engine.fill_leg(10.0, "SELL", code="US.SPY250718C00520000", qty=1)
    assert engine.client.is_unlocked is True


def test_fill_leg_raises_stop_requested_when_sentinel_present(logger, tmp_path, monkeypatch):
    stop_path = tmp_path / "STOP"
    stop_path.write_text("")
    monkeypatch.setattr(config, "STOP_SENTINEL_PATH", str(stop_path))
    engine = _paper_engine(logger)

    with pytest.raises(StopRequested):
        engine.fill_leg(10.0, "SELL", code="US.SPY250718C00520000", qty=1)


# -- enter_trade / exit_trade --------------------------------------------------------


def _cheap_proposal(trade_id="t1"):
    return TradeProposal(
        trade_id=trade_id, strategy="etf_premium", underlying="SPY", structure="short_strangle",
        underlying_price=500.0, legs=_strangle_legs(), credit_received=800.0, stdev_move=5.0,
    )


def test_enter_trade_approved_books_paper_trade(logger):
    engine = _paper_engine(logger)
    trade_id = engine.enter_trade(_cheap_proposal(), entry_ts="2025-01-01T00:00:00", strategy_name="etf_premium")
    assert trade_id == "t1"
    trades = logger.get_trades(mode="paper")
    assert len(trades) == 1
    assert trades.iloc[0]["size_multiplier"] == pytest.approx(1.0)


def test_enter_trade_persists_proposal_size_multiplier(logger):
    engine = _paper_engine(logger)
    proposal = _cheap_proposal()
    proposal.size_multiplier = 1.7
    engine.enter_trade(proposal, entry_ts="2025-01-01T00:00:00", strategy_name="etf_premium")
    trades = logger.get_trades(mode="paper")
    assert trades.iloc[0]["size_multiplier"] == pytest.approx(1.7)


def test_enter_trade_rejected_by_bankroll_not_booked(logger):
    expensive_proposal = TradeProposal(
        trade_id="t1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        underlying_price=500.0, legs=_strangle_legs(), credit_received=1.0, stdev_move=15.0,  # big stress, tiny credit
    )
    engine = _paper_engine(logger, net_liq=1_000.0)  # tiny net_liq forces rejection
    trade_id = engine.enter_trade(expensive_proposal, entry_ts="2025-01-01T00:00:00", strategy_name="etf_premium")
    assert trade_id is None
    assert logger.get_trades(mode="paper").empty


def test_enter_trade_returns_none_when_stop_requested(logger, tmp_path, monkeypatch):
    stop_path = tmp_path / "STOP"
    stop_path.write_text("")
    monkeypatch.setattr(config, "STOP_SENTINEL_PATH", str(stop_path))
    engine = _paper_engine(logger)

    trade_id = engine.enter_trade(_cheap_proposal(), entry_ts="2025-01-01T00:00:00", strategy_name="etf_premium")
    assert trade_id is None
    assert logger.get_trades(mode="paper").empty


def test_exit_trade_updates_net_liq_and_journal(logger):
    engine = _paper_engine(logger)
    engine.enter_trade(_cheap_proposal(), entry_ts="2025-01-01T00:00:00", strategy_name="etf_premium")
    engine.exit_trade("t1", exit_ts="2025-01-08T00:00:00", exit_price=10.0, exit_reason="expired", realized_pnl=750.0)

    assert engine.net_liq == pytest.approx(1_000_750.0)
    trades = logger.get_trades(mode="paper")
    assert trades.iloc[0]["exit_reason"] == "expired"


# -- no real-money path ----------------------------------------------------------------


def test_no_code_path_constructs_real_trade_env():
    import ast
    import inspect

    import execution.order_router as router

    tree = ast.parse(inspect.getsource(router))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "REAL":
            pytest.fail(f"Found a TrdEnv.REAL-shaped reference at line {node.lineno}")
