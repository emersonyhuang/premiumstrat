"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Exercised entirely against fakes/mocks — no real OpenD connection or live order.
"""
import pandas as pd
import pytest

from gateway.live_data_source import LiveDataSource


class FakeClient:
    def __init__(self):
        self.snapshot_calls = []
        self.chain_calls = []

    def get_market_snapshot(self, codes):
        self.snapshot_calls.append(codes)
        return [{"code": codes[0], "last_price": 123.45}]

    def get_option_chain(self, code, start=None, end=None, option_type="ALL", option_cond_type="ALL"):
        self.chain_calls.append((code, start, end))
        return [
            {"code": "US.SPY250718C00500000", "strike_price": 500.0, "option_type": "CALL", "strike_time": "2025-07-18"},
        ]

    def get_market_snapshot_for_chain(self, codes):
        return codes


def test_get_spot_reads_last_price_from_snapshot():
    client = FakeClient()
    ds = LiveDataSource(client, cache_dir="unused")
    spot = ds.get_spot("US.SPY", quote_date="2025-07-11")
    assert spot == pytest.approx(123.45)
    assert client.snapshot_calls == [["US.SPY"]]


def test_get_spot_raises_on_empty_snapshot():
    client = FakeClient()
    client.get_market_snapshot = lambda codes: []
    ds = LiveDataSource(client, cache_dir="unused")
    with pytest.raises(ValueError):
        ds.get_spot("US.SPY", quote_date="2025-07-11")


def test_get_chain_tracks_live_source_counts(monkeypatch):
    client = FakeClient()

    def fake_snapshot(codes):
        return [
            {
                "code": codes[0], "bid_price": 2.0, "ask_price": 2.1, "last_price": 2.05,
                "option_implied_volatility": 0.18, "option_delta": 0.2, "option_gamma": 0.01,
                "option_theta": -0.02, "option_vega": 0.05, "option_open_interest": 500, "volume": 50,
            }
        ]

    client.get_market_snapshot = fake_snapshot
    ds = LiveDataSource(client, cache_dir="unused")

    chain = ds.get_chain("US.SPY", expiration="2025-07-18", quote_date="2025-07-11")
    assert not chain.empty
    assert ds.chain_source_counts["LIVE"] == len(chain)
