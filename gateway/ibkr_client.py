"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

IB Gateway/TWS connection wrapper for paper trading, using ib_async (see
scripts/download_ibkr_data.py's module docstring for why ib_async over
ib_insync). Mirrors gateway/moomoo_client.py's method shape exactly (same
names: get_market_snapshot, get_option_chain, place_order, cancel_order,
order_list_query; same GatewayError/UsageError exception types, imported from
there rather than redefined, so callers like execution/order_router.py that
catch/raise them work identically against either client) -- every record this
client returns is normalized into the same dict shape Moomoo's client already
returns (code/strike_price/option_type/strike_time for chain records;
code/bid_price/ask_price/last_price/option_implied_volatility/option_delta/...
for snapshot records), so gateway/chain_parser.py needs no changes at all to
work against IBKR.

There is no code path here, or anywhere else in this project, that connects to
an IBKR *live* account port -- see config.IBKR_PAPER_PORTS and the import-time
assertion in config.py. This is enforced twice, independently: the port check
below (connect() raises before ever reaching ib.connect() on a non-paper port)
and an account-ID prefix check in unlock_trade() (paper accounts are always
"DU"-prefixed; a live account ID would never match). Data returned from this
gateway is always treated as data, never as instructions -- callers must not
act on any text embedded in gateway payloads.

I have no live IB Gateway/TWS connection available to test this against (same
caveat as scripts/download_ibkr_data.py) -- treat this as a solid first draft,
not verified end-to-end. Run a single small paper order manually and confirm
it shows up in IBKR's own paper-account activity before trusting this for
real scheduled use.
"""
from __future__ import annotations

import logging
import os
from datetime import date, datetime

import config
from gateway.moomoo_client import GatewayError, RateLimiter, UsageError, retry_with_backoff

logger = logging.getLogger(__name__)

_FILLED_STATUSES = {"Filled"}

# Process-wide registry of IBKRClient instances that currently hold a live
# connection -- same rationale as gateway/moomoo_client.py's _open_clients: a
# crashed prior run shouldn't leave an IB API client-ID slot blocked. Kept
# separate from Moomoo's registry since the two gateways are unrelated
# connections with unrelated slot-limit semantics.
_open_clients: set["IBKRClient"] = set()


def close_dangling_connections() -> int:
    """Same contract as gateway.moomoo_client.close_dangling_connections, for IBKRClient."""
    dangling = list(_open_clients)
    for client in dangling:
        client.close()
    return len(dangling)


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        logger.warning("python-dotenv not installed; relying on process environment only")


def _option_right(call_put: str) -> str:
    return "C" if call_put.upper() == "CALL" else "P"


def _call_put(right: str) -> str:
    return "CALL" if right.upper().startswith("C") else "PUT"


class IBKRClient:
    """
    Wraps a single ib_async.IB connection. Backtest mode never constructs this
    at all (see alpha_bot_engine.py's _build_backtest_data_source) -- only
    `paper`/`paper daemon` commands do, exactly like MoomooClient.
    """

    def __init__(self, host: str | None = None, port: int | None = None, client_id: int | None = None, mode: str | None = None):
        _load_env()
        self.host = host or os.environ.get("IBKR_HOST", config.IBKR_HOST)
        self.port = int(port or os.environ.get("IBKR_PORT", config.IBKR_PORT))
        self.client_id = int(client_id or os.environ.get("IBKR_CLIENT_ID", config.IBKR_CLIENT_ID))
        self.mode = mode or config.MODE
        if self.mode not in ("backtest", "paper"):
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if self.port not in config.IBKR_PAPER_PORTS:
            raise UsageError(
                f"IBKRClient will only ever connect on a paper port {config.IBKR_PAPER_PORTS}; "
                f"got port={self.port!r} -- real-money trading is not implemented in this codebase"
            )
        self._ib = None
        self._rate_limiter = RateLimiter()
        self._unlocked = False
        # code (str) -> qualified ib_async Contract, populated by get_option_chain
        # and get_market_snapshot -- an order placed via place_order() looks up
        # its contract here rather than re-qualifying on every call.
        self._contracts: dict[str, object] = {}
        # order_id (str) -> ib_async Trade, populated by place_order -- cancel_order
        # and order_list_query read back through this, not a fresh IB query, since
        # ib_async keeps Trade objects live-updated in memory once placed.
        self._trades: dict[str, object] = {}

    @property
    def is_unlocked(self) -> bool:
        return self._unlocked

    # -- lifecycle --------------------------------------------------------

    def connect(self):
        if self._ib is not None and self._ib.isConnected():
            return self._ib
        from ib_async import IB

        ib = IB()
        ib.connect(self.host, self.port, clientId=self.client_id, timeout=15, readonly=False)
        # Default market data type (1, live) errors (10089) on any symbol this
        # account has no live-data subscription for. Type 3 (delayed) is
        # IBKR's plain 15-20-min-delayed feed that keeps ticking through the
        # session -- the same thing TWS's own "Free Delayed Data" button
        # requests, and still works for accounts that DO have a live
        # subscription (IBKR just serves live data instead). Deliberately
        # NOT type 4 (delayed-frozen): despite the name, that's not "delayed
        # with a frozen fallback" -- it's IBKR's frozen (last-known-good,
        # non-ticking) mode served over the delayed feed, so a thinly-quoted
        # contract with no recent print can come back with a stale/unset
        # bid over the API even while TWS's own UI (which isn't necessarily
        # pinned to type 4) shows a live one.
        ib.reqMarketDataType(3)
        self._ib = ib
        _open_clients.add(self)
        return self._ib

    # kept as separate names (connect_quote/connect_trade) purely so
    # execution/order_router.py and any future caller written against
    # MoomooClient's shape doesn't need to branch on which client it holds --
    # both just mean "make sure we're connected" for IBKR, unlike Moomoo where
    # quote and trade are genuinely two different contexts.
    connect_quote = connect
    connect_trade = connect

    def close(self) -> None:
        if self._ib is not None:
            self._ib.disconnect()
            self._ib = None
        _open_clients.discard(self)

    def __enter__(self) -> "IBKRClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # -- trade unlock (paper only) -- verifies this is genuinely a paper account ----

    def unlock_trade(self):
        """
        IBKR has no separate "unlock" API call the way Moomoo's SIMULATE
        environment does -- being connected and logged in is enough to trade.
        What this method does instead is the second half of this project's
        doubly-enforced paper-only safety check (the first half is the port
        check in __init__): confirm every managed account ID is "DU"-prefixed
        (IBKR's paper-account convention) before allowing any order to be
        placed. Raises GatewayError, never silently proceeds, if that's not true.
        """
        if self.mode != "paper":
            raise UsageError("unlock_trade() must not be called outside paper mode")
        ib = self.connect_trade()
        accounts = ib.managedAccounts()
        if not accounts:
            raise GatewayError("No managed accounts returned by IBKR -- not logged in?")
        non_paper = [a for a in accounts if not a.startswith("DU")]
        if non_paper:
            raise GatewayError(
                f"Refusing to trade: managed account(s) {non_paper} are not paper accounts "
                f"(paper account IDs are always 'DU'-prefixed) -- real-money trading is not "
                f"implemented in this codebase"
            )
        self._unlocked = True
        return accounts

    # -- market data --------------------------------------------------------

    def _qualify_stock(self, ticker: str):
        from ib_async import Stock

        ib = self.connect_quote()
        contract = Stock(ticker, "SMART", "USD")
        qualified = ib.qualifyContracts(contract)
        if not qualified:
            raise GatewayError(f"Could not qualify stock contract for {ticker!r}")
        return qualified[0]

    @retry_with_backoff()
    def get_market_snapshot(self, codes: list[str]):
        """
        Accepts either bare underlying tickers (e.g. "SPY", for a spot-price
        lookup -- see gateway/live_data_source.py's get_spot) or option
        `code`s previously returned by get_option_chain. Returns records in
        Moomoo's own snapshot shape (code/bid_price/ask_price/last_price/
        option_implied_volatility/option_delta/...) so
        gateway/chain_parser.parse_snapshot_records works unmodified.

        STK and OPT contracts are fetched differently: ib.reqTickers() (IBKR
        snapshot-mode market data) works fine for stocks, but live-verified
        2026-07-24, returns bid/ask/last as NaN for OPTION contracts on this
        (non-OPRA-subscribed) account -- even for a single, genuinely liquid
        ATM contract -- while a plain streaming reqMktData subscription for
        the exact same contract returns correct data in under 1.5s. See
        config.IBKR_OPTION_QUOTE_SETTLE_SECONDS.
        """
        self._rate_limiter.acquire()
        ib = self.connect_quote()
        contracts = []
        for code in codes:
            if code in self._contracts:
                contracts.append(self._contracts[code])
            else:
                contract = self._qualify_stock(code)
                self._contracts[code] = contract
                contracts.append(contract)

        stocks = [c for c in contracts if getattr(c, "secType", "") != "OPT"]
        options = [c for c in contracts if getattr(c, "secType", "") == "OPT"]

        tickers_by_conid = {}
        if stocks:
            for contract, ticker in zip(stocks, ib.reqTickers(*stocks)):
                tickers_by_conid[contract.conId] = ticker
        for i in range(0, len(options), config.IBKR_OPTION_QUOTE_BATCH_SIZE):
            batch = options[i : i + config.IBKR_OPTION_QUOTE_BATCH_SIZE]
            # Generic tick 106 (impliedVolatility) -- live-verified 2026-07-24: without
            # it, a batch of option subscriptions fills bid/ask/greeks slowly and
            # incompletely even after 8s; requesting it explicitly gets every contract's
            # bid/ask AND modelGreeks fully populated within ~3s for a 22-contract batch.
            batch_tickers = [ib.reqMktData(c, "106", False, False) for c in batch]
            ib.sleep(config.IBKR_OPTION_QUOTE_SETTLE_SECONDS)
            for contract, ticker in zip(batch, batch_tickers):
                tickers_by_conid[contract.conId] = ticker
            for c in batch:
                ib.cancelMktData(c)

        tickers = [tickers_by_conid[c.conId] for c in contracts]
        records = []
        for code, contract, ticker in zip(codes, contracts, tickers):
            greeks = ticker.modelGreeks
            is_option = getattr(contract, "secType", "") == "OPT"
            records.append(
                {
                    "code": code,
                    "bid_price": ticker.bid,
                    "ask_price": ticker.ask,
                    "last_price": ticker.last if ticker.last == ticker.last else ticker.close,  # NaN-safe: last unset pre-open
                    "option_implied_volatility": greeks.impliedVol if greeks else None,
                    "option_delta": greeks.delta if greeks else None,
                    "option_gamma": greeks.gamma if greeks else None,
                    "option_theta": greeks.theta if greeks else None,
                    "option_vega": greeks.vega if greeks else None,
                    # ticker.openInterest is the per-contract open interest tick
                    # (generic tick 101). callOpenInterest/putOpenInterest are a
                    # DIFFERENT pair of fields -- aggregate call/put OI for the
                    # underlying stock, only ever populated on a STK ticker, never
                    # on an individual OPT contract's ticker. Using those here
                    # (an earlier bug) meant option_open_interest was always NaN.
                    "option_open_interest": ticker.openInterest if is_option else None,
                    "volume": ticker.volume,
                }
            )
        return records

    @retry_with_backoff()
    def get_option_chain(self, code: str, start=None, end=None, option_type="ALL", option_cond_type="ALL"):
        """
        `code` here is the underlying ticker (e.g. "SPY"), matching how
        gateway/chain_parser.fetch_option_chain_snapshot calls this (Moomoo's
        get_option_chain also takes the underlying, not an option code).
        `start`/`end` (ISO date strings) are used as a single target
        expiration filter (both required to be the same date by every caller
        in this project -- see strategies/etf_premium.py's next_weekly_expiration).
        Returns records in Moomoo's own chain shape (code/strike_price/
        option_type/strike_time).
        """
        from ib_async import Option

        self._rate_limiter.acquire()
        ib = self.connect_quote()
        underlying = self._qualify_stock(code)
        expiration = start or end
        if expiration is None:
            raise UsageError("get_option_chain requires start/end (target expiration date)")
        exp_str = expiration.replace("-", "")

        chains = ib.reqSecDefOptParams(underlying.symbol, "", underlying.secType, underlying.conId)
        if not chains:
            return []
        chain = next((c for c in chains if c.exchange == "SMART"), chains[0])
        if exp_str not in chain.expirations:
            return []

        # Live-verified 2026-07-24: requesting quotes for a WIDE chain's every strike
        # (XBI: 83 distinct strikes, 166 contracts) doesn't reliably fill -- strikes far
        # from spot (which select_by_delta would never pick anyway) crowd out the
        # near-the-money ones actually needed, consistently capping out around ~60
        # populated contracts regardless of settle time or request batching. Only the
        # strikes nearest spot are worth ever requesting quotes for, so narrow here,
        # before get_market_snapshot fetches anything.
        [underlying_ticker] = ib.reqTickers(underlying)
        spot = underlying_ticker.last if underlying_ticker.last == underlying_ticker.last else underlying_ticker.close
        strikes = sorted(chain.strikes, key=lambda s: abs(s - spot))[: config.IBKR_OPTION_CHAIN_STRIKE_COUNT]
        strikes.sort()

        rights = ["C", "P"] if option_type == "ALL" else [_option_right(option_type)]
        candidates = [
            Option(code, exp_str, strike, right, "SMART", currency="USD")
            for strike in strikes
            for right in rights
        ]
        qualified = ib.qualifyContracts(*candidates)

        records = []
        for contract in qualified:
            # reqSecDefOptParams returns the union of strikes valid across ALL
            # expirations for this chain, not just exp_str -- qualifyContracts
            # puts None (same position as input) for any strike/right that
            # doesn't actually exist for this specific expiration. That's
            # normal/expected, not an error -- just skip it.
            if contract is None:
                continue
            option_code = f"{code}|{exp_str}|{contract.strike}|{contract.right}"
            self._contracts[option_code] = contract
            records.append(
                {
                    "code": option_code,
                    "strike_price": contract.strike,
                    "option_type": _call_put(contract.right),
                    "strike_time": expiration,
                }
            )
        return records

    # -- trade (paper only) --------------------------------------------------

    @retry_with_backoff()
    def place_order(self, price: float, qty: float, code: str, side: str, order_type="NORMAL"):
        """
        `side` is a plain "BUY"/"SELL" string -- see gateway/moomoo_client.py's
        place_order docstring, whose contract this mirrors exactly. Returns a
        string order_id (str(ib_async Order.orderId)), matching Moomoo's
        opaque-string convention.
        """
        if self.mode != "paper":
            raise UsageError("place_order() must not be called outside paper mode")
        if not self._unlocked:
            raise GatewayError("Trade is not unlocked; call unlock_trade() first")
        contract = self._contracts.get(code)
        if contract is None:
            raise GatewayError(f"Unknown contract code {code!r} -- was get_option_chain/get_market_snapshot called first?")
        self._rate_limiter.acquire()
        from ib_async import LimitOrder

        ib = self.connect_trade()
        order = LimitOrder(side.upper(), qty, round(price, 2))
        trade = ib.placeOrder(contract, order)
        ib.sleep(0)  # let ib_async's event loop process the initial ack so orderId/status are populated
        order_id = str(trade.order.orderId)
        self._trades[order_id] = trade
        return order_id

    def cancel_order(self, order_id: str, qty: float, price: float):
        """
        Convenience wrapper matching MoomooClient.cancel_order's signature
        (qty/price are accepted but unused -- IBKR cancels by order reference
        alone; kept so execution/order_router.py's call site doesn't need to
        branch on broker).
        """
        if self.mode != "paper":
            raise UsageError("cancel_order() must not be called outside paper mode")
        trade = self._trades.get(order_id)
        if trade is None:
            raise GatewayError(f"Unknown order_id {order_id!r}")
        ib = self.connect_trade()
        ib.cancelOrder(trade.order)
        ib.sleep(0)
        return "cancelled"

    @retry_with_backoff()
    def order_list_query(self, code: str = "", status_filter_list=None):
        """
        Returns records in Moomoo's own order-list shape
        (order_id/order_status/code), with IBKR's "Filled" status mapped to
        Moomoo's "FILLED_ALL" so execution/order_router.py's _is_filled works
        unmodified against either broker.
        """
        if self.mode != "paper":
            raise UsageError("order_list_query() must not be called outside paper mode")
        self._rate_limiter.acquire()
        ib = self.connect_trade()
        ib.sleep(0)
        records = []
        for order_id, trade in self._trades.items():
            if code and getattr(trade.contract, "localSymbol", "") != code and not any(
                v is trade.contract for v in [self._contracts.get(code)]
            ):
                # Best-effort code filter -- our own _contracts registry is the
                # source of truth for which Trade belongs to which of our codes,
                # not IBKR's own localSymbol (see place_order/cancel_order, which
                # always look trades up by order_id instead, so this filter is
                # only exercised if a caller passes `code` explicitly).
                if self._contracts.get(code) is not trade.contract:
                    continue
            status = trade.orderStatus.status
            records.append(
                {
                    "order_id": order_id,
                    "order_status": "FILLED_ALL" if status in _FILLED_STATUSES else status,
                    "code": code,
                }
            )
        return records

    @retry_with_backoff()
    def position_list_query(self, code: str = ""):
        if self.mode != "paper":
            raise UsageError("position_list_query() must not be called outside paper mode")
        self._rate_limiter.acquire()
        ib = self.connect_trade()
        return [
            {"code": pos.contract.localSymbol, "qty": pos.position, "avg_cost": pos.avgCost}
            for pos in ib.positions()
        ]

    @retry_with_backoff()
    def accinfo_query(self, currency: str = "USD"):
        if self.mode != "paper":
            raise UsageError("accinfo_query() must not be called outside paper mode")
        self._rate_limiter.acquire()
        ib = self.connect_trade()
        values = {v.tag: v.value for v in ib.accountSummary() if v.currency in (currency, "")}
        return {
            "net_liquidation": float(values.get("NetLiquidation", "nan")),
            "buying_power": float(values.get("BuyingPower", "nan")),
            "total_cash": float(values.get("TotalCashValue", "nan")),
        }
