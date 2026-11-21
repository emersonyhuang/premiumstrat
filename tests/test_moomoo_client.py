"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

All gateway calls are exercised against fakes/mocks here — nothing in this test
module makes a real OpenD connection or places a real order.
"""
import pytest

import config
from gateway.moomoo_client import GatewayError, MoomooClient, RateLimiter, retry_with_backoff


class FakeQuoteCtx:
    def __init__(self, host=None, port=None):
        self.host = host
        self.port = port
        self.closed = False

    def get_market_snapshot(self, codes):
        import moomoo

        return moomoo.RET_OK, [{"code": c, "last_price": 1.0} for c in codes]

    def get_global_state(self):
        import moomoo

        return moomoo.RET_OK, {"market_us": "OPEN"}

    def close(self):
        self.closed = True


class FailingQuoteCtx(FakeQuoteCtx):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.calls = 0

    def get_market_snapshot(self, codes):
        self.calls += 1
        raise RuntimeError("simulated transient network failure")


class FakeTradeCtx:
    def __init__(self, filter_trdmarket=None, host=None, port=None):
        self.filter_trdmarket = filter_trdmarket
        self.host = host
        self.port = port
        self.unlocked = False
        self.closed = False
        self.placed_orders = []

    def unlock_trade(self, password_md5=None, is_unlock=True):
        import moomoo

        self.unlocked = True
        return moomoo.RET_OK, "unlocked"

    def place_order(self, price, qty, code, trd_side, order_type, trd_env):
        import moomoo

        assert trd_env == moomoo.TrdEnv.SIMULATE
        self.placed_orders.append((price, qty, code, trd_side, order_type, trd_env))
        return moomoo.RET_OK, "sim-1"  # real SDK returns a plain order_id string

    def modify_order(self, modify_order_op, order_id, qty, price, trd_env):
        import moomoo

        assert trd_env == moomoo.TrdEnv.SIMULATE
        self.modify_calls = getattr(self, "modify_calls", [])
        self.modify_calls.append((modify_order_op, order_id, qty, price))
        return moomoo.RET_OK, "modified"

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def patch_moomoo(monkeypatch):
    import moomoo

    from gateway import moomoo_client

    monkeypatch.setattr(moomoo, "OpenQuoteContext", FakeQuoteCtx)
    monkeypatch.setattr(moomoo, "OpenSecTradeContext", FakeTradeCtx)
    monkeypatch.setenv("MOOMOO_UNLOCK_PWD_MD5", "deadbeef")
    # The dangling-connection registry is a process-wide global; make sure one
    # test's leftover (intentionally undangling-cleaned-up) client can never
    # bleed into another test's assertions.
    moomoo_client._open_clients.clear()
    yield
    moomoo_client._open_clients.clear()


def test_get_market_snapshot_returns_data():
    client = MoomooClient(mode="backtest")
    data = client.get_market_snapshot(["US.SPY250718C500000"])
    assert data[0]["code"] == "US.SPY250718C500000"



def test_backtest_mode_cannot_construct_trade_context():
    client = MoomooClient(mode="backtest")
    with pytest.raises(RuntimeError):
        client.connect_trade()


def test_backtest_mode_cannot_place_order():
    client = MoomooClient(mode="backtest")
    with pytest.raises(RuntimeError):
        client.place_order(price=1.0, qty=1, code="US.SPY250718C500000", side="SELL")


def test_paper_mode_unlock_trade_uses_md5_env_var(monkeypatch):
    client = MoomooClient(mode="paper")
    data = client.unlock_trade()
    assert data == "unlocked"
    assert client._unlocked is True


def test_paper_mode_unlock_trade_fails_without_env_var(monkeypatch):
    monkeypatch.delenv("MOOMOO_UNLOCK_PWD_MD5", raising=False)
    client = MoomooClient(mode="paper")
    with pytest.raises(GatewayError):
        client.unlock_trade()


def test_paper_mode_place_order_requires_unlock_first():
    client = MoomooClient(mode="paper")
    with pytest.raises(GatewayError):
        client.place_order(price=1.0, qty=1, code="US.SPY250718C500000", side="SELL")


def test_paper_mode_place_order_routes_to_simulate_env():
    import moomoo

    client = MoomooClient(mode="paper")
    client.unlock_trade()
    result = client.place_order(price=1.0, qty=1, code="US.SPY250718C500000", side="SELL")
    assert result == "sim-1"
    trade_ctx = client._trade_ctx
    assert trade_ctx.placed_orders[0][5] == moomoo.TrdEnv.SIMULATE


def test_paper_mode_place_order_maps_plain_side_string_to_native_trd_side_enum():
    """
    place_order's public contract is a plain "BUY"/"SELL" string (see its
    docstring) -- this is what makes execution/order_router.py broker-agnostic.
    The mapping to Moomoo's own TrdSide enum must happen inside place_order.
    """
    import moomoo

    client = MoomooClient(mode="paper")
    client.unlock_trade()
    client.place_order(price=1.0, qty=1, code="US.SPY250718C500000", side="SELL")
    client.place_order(price=1.0, qty=1, code="US.SPY250718C500000", side="BUY")

    trade_ctx = client._trade_ctx
    assert trade_ctx.placed_orders[0][3] == moomoo.TrdSide.SELL
    assert trade_ctx.placed_orders[1][3] == moomoo.TrdSide.BUY


def test_cancel_order_uses_modify_order_op_cancel():
    import moomoo

    client = MoomooClient(mode="paper")
    client.unlock_trade()
    client.place_order(price=1.0, qty=1, code="US.SPY250718C500000", side="SELL")
    client.cancel_order(order_id="sim-1", qty=1, price=1.0)

    trade_ctx = client._trade_ctx
    assert trade_ctx.modify_calls[0][0] == moomoo.ModifyOrderOp.CANCEL
    assert trade_ctx.modify_calls[0][1] == "sim-1"


def test_no_code_path_constructs_real_trade_env():
    """There must be no way, via any public method, to place an order against TrdEnv.REAL.

    Walks the actual AST (not raw source text) so mentions of "TrdEnv.REAL" in
    docstrings/comments don't produce false positives or false negatives.
    """
    import ast
    import inspect

    import gateway.moomoo_client as mc

    tree = ast.parse(inspect.getsource(mc))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "REAL":
            pytest.fail(f"Found a TrdEnv.REAL-shaped reference at line {node.lineno}")
    assert config.TRD_ENV == "SIMULATE"


def test_retry_with_backoff_retries_then_raises_gateway_error(monkeypatch):
    monkeypatch.setattr("gateway.moomoo_client.time.sleep", lambda *_: None)
    calls = {"n": 0}

    @retry_with_backoff(max_attempts=3, base_delay=0.0)
    def flaky():
        calls["n"] += 1
        raise ValueError("boom")

    with pytest.raises(GatewayError):
        flaky()
    assert calls["n"] == 3


def test_retry_with_backoff_succeeds_after_transient_failure(monkeypatch):
    monkeypatch.setattr("gateway.moomoo_client.time.sleep", lambda *_: None)
    calls = {"n": 0}

    @retry_with_backoff(max_attempts=3, base_delay=0.0)
    def flaky():
        calls["n"] += 1
        if calls["n"] < 2:
            raise ValueError("boom")
        return "ok"

    assert flaky() == "ok"
    assert calls["n"] == 2


def test_rate_limiter_throttles_when_quota_exhausted(monkeypatch):
    times = iter([0.0, 0.0, 0.0, 0.05, 0.05])
    monkeypatch.setattr("gateway.moomoo_client.time.monotonic", lambda: next(times))
    slept = []
    monkeypatch.setattr("gateway.moomoo_client.time.sleep", lambda s: slept.append(s))

    limiter = RateLimiter(max_requests=2, window_seconds=10)
    limiter.acquire()
    limiter.acquire()
    limiter.acquire()  # third call within window should sleep
    assert len(slept) == 1
    assert slept[0] > 0


def test_get_market_snapshot_wraps_persistent_failure_as_gateway_error(monkeypatch):
    import moomoo

    monkeypatch.setattr(moomoo, "OpenQuoteContext", FailingQuoteCtx)
    monkeypatch.setattr("gateway.moomoo_client.time.sleep", lambda *_: None)
    client = MoomooClient(mode="backtest")
    with pytest.raises(GatewayError):
        client.get_market_snapshot(["US.SPY250718C500000"])


# -- dangling-connection registry ------------------------------------------------


def test_client_with_no_connection_opened_is_never_registered():
    from gateway import moomoo_client

    MoomooClient(mode="backtest")  # constructed but never actually connects
    assert len(moomoo_client._open_clients) == 0


def test_connecting_quote_registers_client_as_open():
    from gateway import moomoo_client

    client = MoomooClient(mode="backtest")
    client.get_market_snapshot(["US.SPY250718C500000"])  # triggers connect_quote()
    assert client in moomoo_client._open_clients


def test_close_deregisters_client():
    from gateway import moomoo_client

    client = MoomooClient(mode="backtest")
    client.get_market_snapshot(["US.SPY250718C500000"])
    client.close()
    assert client not in moomoo_client._open_clients


def test_close_dangling_connections_closes_and_clears_leftover_clients():
    from gateway.moomoo_client import close_dangling_connections

    leftover = MoomooClient(mode="backtest")
    leftover.get_market_snapshot(["US.SPY250718C500000"])  # opens a connection, never closed by the caller
    assert leftover._quote_ctx is not None

    closed_count = close_dangling_connections()

    assert closed_count == 1
    assert leftover._quote_ctx is None  # close() ran


def test_close_dangling_connections_is_a_no_op_when_nothing_is_open():
    from gateway.moomoo_client import close_dangling_connections

    assert close_dangling_connections() == 0


def test_close_dangling_connections_does_not_reclose_a_properly_closed_client():
    from gateway.moomoo_client import close_dangling_connections

    client = MoomooClient(mode="backtest")
    client.get_market_snapshot(["US.SPY250718C500000"])
    client.close()  # well-behaved caller already cleaned up

    assert close_dangling_connections() == 0  # nothing left dangling to close
