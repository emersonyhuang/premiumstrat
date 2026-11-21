"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Live-gateway counterpart to backtest.data_loader.HistoricalDataSource, exposing the
same method shape (get_price_series / get_iv_series / get_spot / get_chain) so
strategy modules can be handed either one without branching on mode. Spot quotes
and option chains come from the live OpenD gateway; price/IV *history* (needed for
the VRP screen's lookback window) still comes from the local cache used in backtest
mode — a live tick feed isn't a substitute for a multi-year history, and this
project does not bundle a market-data vendor to backfill it automatically.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from backtest.data_loader import HistoricalDataSource
from gateway.chain_parser import fetch_option_chain_snapshot


class LiveDataSource:
    def __init__(self, client: Any, cache_dir: str | Path | None = None):
        """
        `client` is any broker client exposing get_market_snapshot/get_option_chain
        in Moomoo's own record shape -- gateway.moomoo_client.MoomooClient or
        gateway.ibkr_client.IBKRClient. See gateway/ibkr_client.py's module
        docstring for why IBKR's client returns that same shape.
        """
        self.client = client
        self._history = HistoricalDataSource(cache_dir=cache_dir)
        # Paper mode doesn't distinguish MODELED/HISTORICAL chain data the way a
        # backtest does, but we still track a count for symmetry with reporting.
        self.chain_source_counts = {"LIVE": 0}

    def get_price_series(self, ticker: str):
        return self._history.get_price_series(ticker)

    def get_iv_series(self, ticker: str):
        return self._history.get_iv_series(ticker)

    def get_spot(self, ticker: str, quote_date=None) -> float:
        snapshot = self.client.get_market_snapshot([ticker])
        if not snapshot:
            raise ValueError(f"No live snapshot returned for {ticker!r}")
        return float(snapshot[0]["last_price"])

    def get_chain(self, ticker: str, expiration, quote_date=None, strikes=None):
        chain = fetch_option_chain_snapshot(self.client, ticker, expiration, quote_date=quote_date)
        self.chain_source_counts["LIVE"] += len(chain)
        return chain
