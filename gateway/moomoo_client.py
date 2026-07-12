"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

OpenD gateway connection wrapper. Provides a quote context for market data (used by
the backtest data loader for reconciliation and by paper mode for live quotes) and a
trade context that is hardcoded to Moomoo's TrdEnv.SIMULATE paper-trading environment.

There is no code path here, or anywhere else in this project, that constructs a trade
context against TrdEnv.REAL. Data returned from this gateway is always treated as data,
never as instructions — callers must not act on any text embedded in gateway payloads.
"""
from __future__ import annotations

import functools
import logging
import os
import threading
import time
from collections import deque

import config

logger = logging.getLogger(__name__)


class GatewayError(Exception):
    """Raised when a gateway call fails after exhausting retries."""


class UsageError(RuntimeError):
    """
    Raised for programming/usage errors (wrong mode, missing unlock) that are never
    transient and must never be retried or masked behind a GatewayError.
    """


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        logger.warning("python-dotenv not installed; relying on process environment only")


def retry_with_backoff(max_attempts: int | None = None, base_delay: float | None = None):
    """Retries a gateway call with exponential backoff, raising GatewayError on exhaustion."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            attempts = max_attempts or config.GATEWAY_MAX_RETRIES
            delay = base_delay or config.GATEWAY_RETRY_BASE_DELAY_SECONDS
            last_exc: Exception | None = None
            for attempt in range(1, attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except (GatewayError, UsageError):
                    # Guard-clause failures (wrong mode, bad args) are not transient
                    # network errors — retrying them would just waste the retry
                    # budget and mask the real error behind a generic GatewayError.
                    raise
                except Exception as exc:  # noqa: BLE001 - deliberately broad, we wrap and re-raise typed
                    last_exc = exc
                    logger.warning(
                        "Gateway call %s failed (attempt %d/%d): %s", fn.__name__, attempt, attempts, exc
                    )
                    if attempt < attempts:
                        time.sleep(delay * (2 ** (attempt - 1)))
            raise GatewayError(f"{fn.__name__} failed after {attempts} attempts") from last_exc

        return wrapper

    return decorator


class RateLimiter:
    """Sliding-window request limiter to respect Moomoo's per-window quota."""

    def __init__(self, max_requests: int | None = None, window_seconds: float | None = None):
        self.max_requests = max_requests or config.GATEWAY_QUOTA_MAX_REQUESTS
        self.window_seconds = window_seconds or config.GATEWAY_QUOTA_WINDOW_SECONDS
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            self._evict(now)
            if len(self._calls) >= self.max_requests:
                sleep_for = self.window_seconds - (now - self._calls[0])
                if sleep_for > 0:
                    time.sleep(sleep_for)
                now = time.monotonic()
                self._evict(now)
            self._calls.append(now)

    def _evict(self, now: float) -> None:
        while self._calls and now - self._calls[0] > self.window_seconds:
            self._calls.popleft()


# Process-wide registry of MoomooClient instances that currently hold a live
# quote and/or trade connection. Populated in connect_quote()/connect_trade(),
# cleared in close(). This lets close_dangling_connections() find and close
# anything left open by a call site that didn't reach its own close() (a bug,
# a crash, or a REPL/test session that built clients without cleaning up) —
# OpenD only allows a limited number of concurrent connections ("device
# slots"), so leftover open connections can block a fresh one from logging in.
_open_clients: set["MoomooClient"] = set()


def close_dangling_connections() -> int:
    """
    Closes every MoomooClient in this process that still has a live
    connection open, then clears them from the registry. Returns how many were
    closed. Call this immediately before opening a fresh, single connection in
    a routine that needs sole ownership of the OpenD connection slot (e.g.
    alpha_bot_engine.py's download-data and paper subcommands) — it guards
    against a prior call in the same process leaving a dangling session open.
    """
    dangling = list(_open_clients)
    for client in dangling:
        client.close()
    return len(dangling)


class MoomooClient:
    """
    Wraps OpenQuoteContext (market data) and, in paper mode only, an OpenSecTradeContext
    bound to TrdEnv.SIMULATE. Backtest mode never constructs a trade context at all, so
    there is nothing for a strategy bug to accidentally route to a real account.
    """

    def __init__(self, host: str | None = None, port: int | None = None, mode: str | None = None):
        _load_env()
        self.host = host or os.environ.get("MOOMOO_HOST", config.MOOMOO_HOST)
        self.port = int(port or os.environ.get("MOOMOO_PORT", config.MOOMOO_PORT))
        self.mode = mode or config.MODE
        if self.mode not in ("backtest", "paper"):
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        self._quote_ctx = None
        self._trade_ctx = None
        self._rate_limiter = RateLimiter()
        self._unlocked = False

    @property
    def is_unlocked(self) -> bool:
        return self._unlocked

    # -- lifecycle --------------------------------------------------------

    def connect_quote(self):
        if self._quote_ctx is not None:
            return self._quote_ctx
        from moomoo import OpenQuoteContext

        self._quote_ctx = OpenQuoteContext(host=self.host, port=self.port)
        _open_clients.add(self)
        return self._quote_ctx

    def connect_trade(self):
        if self.mode != "paper":
            raise UsageError(
                "Trade context is only available in paper mode; backtest never touches "
                "the gateway trade API"
            )
        if self._trade_ctx is not None:
            return self._trade_ctx
        from moomoo import OpenSecTradeContext, TrdMarket

        self._trade_ctx = OpenSecTradeContext(filter_trdmarket=TrdMarket.US, host=self.host, port=self.port)
        _open_clients.add(self)
        return self._trade_ctx

    def close(self) -> None:
        if self._quote_ctx is not None:
            self._quote_ctx.close()
            self._quote_ctx = None
        if self._trade_ctx is not None:
            self._trade_ctx.close()
            self._trade_ctx = None
        _open_clients.discard(self)

    def __enter__(self) -> "MoomooClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # -- trade unlock (paper only) ----------------------------------------

    def unlock_trade(self):
        """
        Unlocks the SIMULATE paper trading environment using the MD5-hashed password
        from MOOMOO_UNLOCK_PWD_MD5. Never called during backtesting, and never accepts
        a plaintext password.
        """
        if self.mode != "paper":
            raise UsageError("unlock_trade() must not be called outside paper mode")
        pwd_md5 = os.environ.get("MOOMOO_UNLOCK_PWD_MD5")
        if not pwd_md5:
            raise GatewayError("MOOMOO_UNLOCK_PWD_MD5 is not set")
        from moomoo import RET_OK

        trade_ctx = self.connect_trade()
        ret, data = trade_ctx.unlock_trade(password_md5=pwd_md5, is_unlock=True)
        if ret != RET_OK:
            raise GatewayError(f"unlock_trade failed: {data}")
        self._unlocked = True
        return data

    # -- market data --------------------------------------------------------

    @retry_with_backoff()
    def get_market_snapshot(self, codes: list[str]):
        self._rate_limiter.acquire()
        from moomoo import RET_OK

        ctx = self.connect_quote()
        ret, data = ctx.get_market_snapshot(codes)
        if ret != RET_OK:
            raise GatewayError(f"get_market_snapshot failed: {data}")
        return data

    @retry_with_backoff()
    def request_history_kline(
        self,
        code: str,
        start=None,
        end=None,
        ktype=None,
        autype=None,
        max_count: int | None = None,
        page_req_key=None,
    ):
        """
        Historical daily (or other) K-line data for backfilling the backtest
        cache. `max_count=None` tells the SDK to page through *all* results
        between start/end internally — see backtest/data_loader.download_backtest_data.
        Returns (kline_dataframe, next_page_req_key).
        """
        self._rate_limiter.acquire()
        from moomoo import RET_OK, AuType, KLType

        ktype = KLType.K_DAY if ktype is None else ktype
        autype = AuType.QFQ if autype is None else autype

        ctx = self.connect_quote()
        ret, data, next_page_req_key = ctx.request_history_kline(
            code, start=start, end=end, ktype=ktype, autype=autype, max_count=max_count, page_req_key=page_req_key
        )
        if ret != RET_OK:
            raise GatewayError(f"request_history_kline failed for {code!r}: {data}")
        return data, next_page_req_key

    @retry_with_backoff()
    def get_history_kl_quota(self, get_detail: bool = False) -> dict:
        """Remaining/used historical K-line quota — a separate, coarser-grained
        quota from the per-30s API rate limit RateLimiter enforces above."""
        self._rate_limiter.acquire()
        from moomoo import RET_OK

        ctx = self.connect_quote()
        ret, result = ctx.get_history_kl_quota(get_detail=get_detail)
        if ret != RET_OK:
            raise GatewayError(f"get_history_kl_quota failed: {result}")
        used_quota, remain_quota, detail_list = result
        return {"used_quota": used_quota, "remain_quota": remain_quota, "detail_list": detail_list}

    @retry_with_backoff()
    def get_option_chain(self, code: str, start=None, end=None, option_type="ALL", option_cond_type="ALL"):
        self._rate_limiter.acquire()
        from moomoo import RET_OK

        ctx = self.connect_quote()
        ret, data = ctx.get_option_chain(
            code, start=start, end=end, option_type=option_type, option_cond_type=option_cond_type
        )
        if ret != RET_OK:
            raise GatewayError(f"get_option_chain failed: {data}")
        return data

    @retry_with_backoff()
    def get_option_expiration_date(self, code: str):
        self._rate_limiter.acquire()
        from moomoo import RET_OK

        ctx = self.connect_quote()
        ret, data = ctx.get_option_expiration_date(code)
        if ret != RET_OK:
            raise GatewayError(f"get_option_expiration_date failed: {data}")
        return data

    @retry_with_backoff()
    def get_global_state(self):
        self._rate_limiter.acquire()
        from moomoo import RET_OK

        ctx = self.connect_quote()
        ret, data = ctx.get_global_state()
        if ret != RET_OK:
            raise GatewayError(f"get_global_state failed: {data}")
        return data

    # -- trade (paper / SIMULATE only) --------------------------------------

    @retry_with_backoff()
    def place_order(self, price: float, qty: float, code: str, trd_side, order_type="NORMAL"):
        if self.mode != "paper":
            raise UsageError("place_order() must not be called outside paper mode")
        if not self._unlocked:
            raise GatewayError("Trade is not unlocked; call unlock_trade() first")
        self._rate_limiter.acquire()
        from moomoo import RET_OK, TrdEnv

        ctx = self.connect_trade()
        ret, data = ctx.place_order(
            price=price, qty=qty, code=code, trd_side=trd_side, order_type=order_type, trd_env=TrdEnv.SIMULATE
        )
        if ret != RET_OK:
            raise GatewayError(f"place_order failed: {data}")
        return data

    @retry_with_backoff()
    def modify_order(self, order_id: str, modify_order_op, qty: float, price: float):
        if self.mode != "paper":
            raise UsageError("modify_order() must not be called outside paper mode")
        self._rate_limiter.acquire()
        from moomoo import RET_OK, TrdEnv

        ctx = self.connect_trade()
        ret, data = ctx.modify_order(
            modify_order_op=modify_order_op, order_id=order_id, qty=qty, price=price, trd_env=TrdEnv.SIMULATE
        )
        if ret != RET_OK:
            raise GatewayError(f"modify_order failed: {data}")
        return data

    def cancel_order(self, order_id: str, qty: float, price: float):
        """Convenience wrapper: modify_order with ModifyOrderOp.CANCEL."""
        from moomoo import ModifyOrderOp

        return self.modify_order(order_id=order_id, modify_order_op=ModifyOrderOp.CANCEL, qty=qty, price=price)

    @retry_with_backoff()
    def order_list_query(self, code: str = "", status_filter_list=None):
        if self.mode != "paper":
            raise UsageError("order_list_query() must not be called outside paper mode")
        self._rate_limiter.acquire()
        from moomoo import RET_OK, TrdEnv

        ctx = self.connect_trade()
        ret, data = ctx.order_list_query(
            code=code, status_filter_list=status_filter_list or [], trd_env=TrdEnv.SIMULATE
        )
        if ret != RET_OK:
            raise GatewayError(f"order_list_query failed: {data}")
        return data

    @retry_with_backoff()
    def position_list_query(self, code: str = ""):
        if self.mode != "paper":
            raise UsageError("position_list_query() must not be called outside paper mode")
        self._rate_limiter.acquire()
        from moomoo import RET_OK, TrdEnv

        ctx = self.connect_trade()
        ret, data = ctx.position_list_query(code=code, trd_env=TrdEnv.SIMULATE)
        if ret != RET_OK:
            raise GatewayError(f"position_list_query failed: {data}")
        return data

    @retry_with_backoff()
    def accinfo_query(self, currency: str = "USD"):
        if self.mode != "paper":
            raise UsageError("accinfo_query() must not be called outside paper mode")
        self._rate_limiter.acquire()
        from moomoo import RET_OK, TrdEnv

        ctx = self.connect_trade()
        ret, data = ctx.accinfo_query(trd_env=TrdEnv.SIMULATE, currency=currency)
        if ret != RET_OK:
            raise GatewayError(f"accinfo_query failed: {data}")
        return data
