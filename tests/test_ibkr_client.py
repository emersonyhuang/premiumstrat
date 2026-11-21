"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

All gateway calls are exercised against fakes/mocks here — nothing in this test
module makes a real IB Gateway/TWS connection or places a real order.
"""
import pytest

import config
from gateway.moomoo_client import GatewayError, UsageError


class FakeContract:
    def __init__(self, secType, symbol="", strike=0.0, right="", conId=None):
        self.secType = secType
        self.symbol = symbol
        self.strike = strike
        self.right = right
        self.conId = conId
        self.localSymbol = f"{symbol}{strike}{right}"


def FakeStock(symbol, exchange, currency):
    return FakeContract(secType="STK", symbol=symbol)


def FakeOption(symbol, lastTradeDateOrContractMonth, strike, right, exchange, multiplier="", currency=""):
    c = FakeContract(secType="OPT", symbol=symbol, strike=strike, right=right)
    c.lastTradeDateOrContractMonth = lastTradeDateOrContractMonth
    return c


class FakeOrder:
    def __init__(self, action, totalQuantity, lmtPrice):
        self.action = action
        self.totalQuantity = totalQuantity
        self.lmtPrice = lmtPrice
        self.orderId = None


def FakeLimitOrder(action, totalQuantity, lmtPrice):
    return FakeOrder(action, totalQuantity, lmtPrice)


class FakeOrderStatus:
    def __init__(self, status="Submitted"):
        self.status = status


class FakeTrade:
    def __init__(self, contract, order, status="Submitted"):
        self.contract = contract
        self.order = order
        self.orderStatus = FakeOrderStatus(status)


class FakeOptionComputation:
    def __init__(self, impliedVol=0.25, delta=0.2, gamma=0.01, theta=-0.02, vega=0.05):
        self.impliedVol = impliedVol
        self.delta = delta
        self.gamma = gamma
        self.theta = theta
        self.vega = vega


class FakeTicker:
    def __init__(self, contract, bid=1.0, ask=1.2, last=1.1, close=1.05, volume=100, is_option=False):
        self.contract = contract
        self.bid = bid
        self.ask = ask
        self.last = last
        self.close = close
        self.volume = volume
        self.openInterest = 500 if is_option else float("nan")
        self.modelGreeks = FakeOptionComputation() if is_option else None


class FakeOptionChain:
    def __init__(self, exchange="SMART", strikes=None, expirations=None):
        self.exchange = exchange
        self.underlyingConId = 1
        self.tradingClass = "SPY"
        self.multiplier = "100"
        self.expirations = expirations or ["20250718"]
        self.strikes = strikes or [480.0, 500.0, 520.0]


class FakeIB:
    def __init__(self):
        self.connected = False
        self._next_conid = 100
        self._next_order_id = 1
        self._trades: dict[int, FakeTrade] = {}
        self.managed_accounts = ["DU1234567"]
        self.account_summary = []
        self.position_list = []

    def connect(self, host, port, clientId, timeout, readonly):
        self.connected = True

    def reqMarketDataType(self, market_data_type):
        pass

    def disconnect(self):
        self.connected = False

    def isConnected(self):
        return self.connected

    def qualifyContracts(self, *contracts):
        for c in contracts:
            if c.conId is None:
                c.conId = self._next_conid
                self._next_conid += 1
        return list(contracts)

    def reqSecDefOptParams(self, underlyingSymbol, futFopExchange, underlyingSecType, underlyingConId):
        return [FakeOptionChain()]

    def reqTickers(self, *contracts):
        return [FakeTicker(c, is_option=(c.secType == "OPT")) for c in contracts]

    def reqMktData(self, contract, genericTickList="", snapshot=False, regulatorySnapshot=False, mktDataOptions=None):
        return FakeTicker(contract, is_option=(contract.secType == "OPT"))

    def cancelMktData(self, contract):
        pass

    def placeOrder(self, contract, order):
        order.orderId = self._next_order_id
        self._next_order_id += 1
        trade = FakeTrade(contract, order, status="Submitted")
        self._trades[order.orderId] = trade
        return trade

    def cancelOrder(self, order):
        trade = self._trades.get(order.orderId)
        if trade is not None:
            trade.orderStatus.status = "Cancelled"

    def managedAccounts(self):
        return self.managed_accounts

    def positions(self, account=""):
        return self.position_list

    def accountSummary(self, account=""):
        return self.account_summary

    def sleep(self, t):
        pass


@pytest.fixture(autouse=True)
def patch_ib_async(monkeypatch):
    import ib_async

    monkeypatch.setattr(ib_async, "IB", FakeIB)
    monkeypatch.setattr(ib_async, "Stock", FakeStock)
    monkeypatch.setattr(ib_async, "Option", FakeOption)
    monkeypatch.setattr(ib_async, "LimitOrder", FakeLimitOrder)

    from gateway import ibkr_client
    ibkr_client._open_clients.clear()
    yield
    ibkr_client._open_clients.clear()


def _connected_paper_client():
    from gateway.ibkr_client import IBKRClient

    client = IBKRClient(mode="paper")
    client.unlock_trade()
    return client


# -- paper-only safety (port + account prefix) -------------------------------


def test_init_rejects_a_live_ibkr_port():
    from gateway.ibkr_client import IBKRClient

    with pytest.raises(UsageError):
        IBKRClient(mode="paper", port=4001)  # IB Gateway live port


def test_init_rejects_tws_live_port():
    from gateway.ibkr_client import IBKRClient

    with pytest.raises(UsageError):
        IBKRClient(mode="paper", port=7496)  # TWS live port


def test_init_accepts_configured_paper_port():
    from gateway.ibkr_client import IBKRClient

    client = IBKRClient(mode="paper", port=4002)
    assert client.port == 4002


def test_unlock_trade_succeeds_for_du_prefixed_paper_account():
    client = _connected_paper_client()
    assert client.is_unlocked is True


def test_unlock_trade_rejects_non_paper_account_id(monkeypatch):
    from gateway.ibkr_client import IBKRClient

    client = IBKRClient(mode="paper")
    ib = client.connect_trade()
    ib.managed_accounts = ["U1234567"]  # live-account-shaped ID (no "DU" prefix)
    with pytest.raises(GatewayError):
        client.unlock_trade()
    assert client.is_unlocked is False


def test_unlock_trade_rejects_when_no_managed_accounts():
    from gateway.ibkr_client import IBKRClient

    client = IBKRClient(mode="paper")
    ib = client.connect_trade()
    ib.managed_accounts = []
    with pytest.raises(GatewayError):
        client.unlock_trade()


def test_no_code_path_constructs_a_live_account_connection():
    """Walks the actual AST so no call site can ever pass a live port literal."""
    import ast
    import inspect

    import gateway.ibkr_client as ic

    tree = ast.parse(inspect.getsource(ic))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value in (4001, 7496):
            pytest.fail(f"Found a live-IBKR-port-shaped literal at line {node.lineno}")
    assert config.IBKR_PORT in config.IBKR_PAPER_PORTS


# -- market data --------------------------------------------------------------


def test_get_market_snapshot_returns_spot_price_for_a_stock_ticker():
    client = _connected_paper_client()
    records = client.get_market_snapshot(["SPY"])
    assert records[0]["code"] == "SPY"
    assert records[0]["last_price"] == pytest.approx(1.1)


def test_get_option_chain_returns_moomoo_shaped_records():
    client = _connected_paper_client()
    records = client.get_option_chain("SPY", start="2025-07-18", end="2025-07-18")
    assert records
    assert {"code", "strike_price", "option_type", "strike_time"} <= records[0].keys()
    assert {r["option_type"] for r in records} == {"CALL", "PUT"}


def test_get_option_chain_returns_empty_when_expiration_not_listed():
    client = _connected_paper_client()
    records = client.get_option_chain("SPY", start="2099-01-01", end="2099-01-01")
    assert records == []


def test_get_market_snapshot_returns_greeks_for_option_codes():
    client = _connected_paper_client()
    chain = client.get_option_chain("SPY", start="2025-07-18", end="2025-07-18")
    code = chain[0]["code"]
    snapshot = client.get_market_snapshot([code])
    assert snapshot[0]["option_delta"] == pytest.approx(0.2)
    assert snapshot[0]["option_implied_volatility"] == pytest.approx(0.25)


# -- trade (paper only) --------------------------------------------------------


def test_place_order_requires_unlock_first():
    from gateway.ibkr_client import IBKRClient

    client = IBKRClient(mode="paper")
    client.get_option_chain("SPY", start="2025-07-18", end="2025-07-18")
    with pytest.raises(GatewayError):
        client.place_order(price=1.0, qty=1, code="SPY|20250718|500.0|C", side="SELL")


def test_place_order_returns_string_order_id_and_tracks_status():
    client = _connected_paper_client()
    chain = client.get_option_chain("SPY", start="2025-07-18", end="2025-07-18")
    code = chain[0]["code"]

    order_id = client.place_order(price=1.0, qty=1, code=code, side="SELL")
    assert isinstance(order_id, str)

    orders = client.order_list_query()
    assert orders[0]["order_id"] == order_id
    assert orders[0]["order_status"] == "Submitted"


def test_place_order_maps_filled_status_to_moomoo_filled_all():
    client = _connected_paper_client()
    chain = client.get_option_chain("SPY", start="2025-07-18", end="2025-07-18")
    code = chain[0]["code"]
    order_id = client.place_order(price=1.0, qty=1, code=code, side="SELL")

    trade = client._trades[order_id]
    trade.orderStatus.status = "Filled"  # simulate a broker fill

    orders = client.order_list_query()
    assert orders[0]["order_status"] == "FILLED_ALL"


def test_place_order_unknown_code_raises():
    client = _connected_paper_client()
    with pytest.raises(GatewayError):
        client.place_order(price=1.0, qty=1, code="never-seen-code", side="SELL")


def test_cancel_order_marks_trade_cancelled():
    client = _connected_paper_client()
    chain = client.get_option_chain("SPY", start="2025-07-18", end="2025-07-18")
    code = chain[0]["code"]
    order_id = client.place_order(price=1.0, qty=1, code=code, side="SELL")

    client.cancel_order(order_id=order_id, qty=1, price=1.0)

    trade = client._trades[order_id]
    assert trade.orderStatus.status == "Cancelled"


def test_cancel_order_unknown_order_id_raises():
    client = _connected_paper_client()
    with pytest.raises(GatewayError):
        client.cancel_order(order_id="never-placed", qty=1, price=1.0)


# -- dangling-connection registry ----------------------------------------------


def test_close_dangling_connections_closes_leftover_clients():
    from gateway.ibkr_client import IBKRClient, close_dangling_connections

    leftover = IBKRClient(mode="paper")
    leftover.connect()
    assert leftover._ib is not None

    closed_count = close_dangling_connections()

    assert closed_count == 1
    assert leftover._ib is None
