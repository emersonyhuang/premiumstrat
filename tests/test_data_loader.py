"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import pandas as pd
import pytest

from backtest import data_loader


def _write_price_csv(cache_dir, ticker, dates, closes):
    path = cache_dir / "prices"
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": dates, "close": closes}).to_csv(path / f"{ticker}.csv", index=False)


def _write_iv_csv(cache_dir, ticker, dates, ivs):
    path = cache_dir / "iv"
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": dates, "iv": ivs}).to_csv(path / f"{ticker}.csv", index=False)


def test_load_price_history_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(data_loader.DataNotFoundError):
        data_loader.load_price_history("NOPE", cache_dir=tmp_path)


def test_load_price_history_round_trip(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=5)
    _write_price_csv(tmp_path, "SPY", dates, [500, 501, 499, 502, 503])
    series = data_loader.load_price_history("SPY", cache_dir=tmp_path)
    assert series.iloc[0] == 500
    assert series.index.is_monotonic_increasing


def test_load_iv_history_missing_file_raises(tmp_path):
    with pytest.raises(data_loader.DataNotFoundError):
        data_loader.load_iv_history("NOPE", cache_dir=tmp_path)


def test_load_historical_chain_returns_none_when_absent(tmp_path):
    result = data_loader.load_historical_chain("SPY", "2025-07-18", "2025-07-11", cache_dir=tmp_path)
    assert result is None


# -- Black-Scholes sanity checks -----------------------------------------------


def test_black_scholes_call_put_parity_approximately_holds():
    spot, strike, t, iv = 100.0, 100.0, 0.25, 0.20
    call = data_loader.black_scholes(spot, strike, t, iv, "CALL", r=0.0, q=0.0)
    put = data_loader.black_scholes(spot, strike, t, iv, "PUT", r=0.0, q=0.0)
    # with r=q=0: C - P = S - K
    assert (call["price"] - put["price"]) == pytest.approx(spot - strike, abs=0.05)


def test_black_scholes_deep_itm_call_delta_near_one():
    greeks = data_loader.black_scholes(spot=200.0, strike=100.0, t_years=0.25, iv=0.20, call_put="CALL")
    assert greeks["delta"] > 0.95


def test_black_scholes_deep_otm_put_delta_near_zero():
    greeks = data_loader.black_scholes(spot=200.0, strike=100.0, t_years=0.25, iv=0.20, call_put="PUT")
    assert abs(greeks["delta"]) < 0.05


def test_black_scholes_zero_dte_returns_intrinsic_value():
    greeks = data_loader.black_scholes(spot=110.0, strike=100.0, t_years=0.0, iv=0.20, call_put="CALL")
    assert greeks["price"] == pytest.approx(10.0)
    assert greeks["gamma"] == 0.0


# -- modeled chain --------------------------------------------------------------


def test_model_chain_snapshot_tags_source_modeled():
    df = data_loader.model_chain_snapshot(
        "SPY", quote_date="2025-07-11", expiration="2025-07-18", spot=500.0, iv=0.18,
        strikes=[480.0, 500.0, 520.0],
    )
    assert set(df["source"]) == {"MODELED"}
    assert set(df["strike"]) == {480.0, 500.0, 520.0}
    assert set(df["call_put"]) == {"CALL", "PUT"}
    assert (df["dte"] == 7).all()


def test_model_chain_snapshot_bid_ask_bracket_mid():
    df = data_loader.model_chain_snapshot(
        "SPY", quote_date="2025-07-11", expiration="2025-07-18", spot=500.0, iv=0.18, strikes=[500.0],
    )
    for _, row in df.iterrows():
        assert row["bid"] <= row["mid"] <= row["ask"]


def test_model_chain_snapshot_default_strike_grid_spans_spot():
    df = data_loader.model_chain_snapshot(
        "SPY", quote_date="2025-07-11", expiration="2025-08-15", spot=500.0, iv=0.18,
    )
    assert df["strike"].min() < 500.0
    assert df["strike"].max() > 500.0


def test_model_chain_snapshot_default_grid_resolves_target_delta_for_short_dated_low_iv_option():
    # Regression test: a fixed 1%-of-spot strike step was far too coarse for a
    # short-dated (weekly), low-IV option — delta could jump straight past a
    # +/-0.03 selection tolerance around a 0.20 target between two adjacent
    # strikes, making every ETF Premium Strategy entry silently fail. The grid
    # must be fine enough near the money to find a ~0.20-delta strike here.
    from gateway.chain_parser import select_by_delta

    df = data_loader.model_chain_snapshot(
        "SPY", quote_date="2024-05-06", expiration="2024-05-17", spot=414.08, iv=0.11,
    )
    call = select_by_delta(df, target_delta=0.20, side="CALL", tolerance=0.03)
    put = select_by_delta(df, target_delta=0.20, side="PUT", tolerance=0.03)
    assert call is not None
    assert put is not None


# -- HistoricalDataSource ---------------------------------------------------------


def test_historical_data_source_get_spot_uses_latest_known_price(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=10)
    closes = [100 + i for i in range(10)]
    _write_price_csv(tmp_path, "SPY", dates, closes)

    ds = data_loader.HistoricalDataSource(cache_dir=tmp_path)
    spot = ds.get_spot("SPY", quote_date=dates[5])
    assert spot == closes[5]


def test_historical_data_source_get_chain_falls_back_to_modeled_and_tracks_counts(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=10)
    closes = [100.0] * 10
    ivs = [0.20] * 10
    _write_price_csv(tmp_path, "SPY", dates, closes)
    _write_iv_csv(tmp_path, "SPY", dates, ivs)

    ds = data_loader.HistoricalDataSource(cache_dir=tmp_path)
    chain = ds.get_chain("SPY", expiration="2024-01-19", quote_date=dates[5], strikes=[95.0, 100.0, 105.0])
    assert set(chain["source"]) == {"MODELED"}
    assert ds.chain_source_counts["MODELED"] == len(chain)
    assert ds.chain_source_counts["HISTORICAL"] == 0


def test_historical_data_source_prefers_real_historical_chain_when_present(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=10)
    _write_price_csv(tmp_path, "SPY", dates, [100.0] * 10)
    _write_iv_csv(tmp_path, "SPY", dates, [0.20] * 10)

    chains_dir = tmp_path / "chains" / "SPY"
    chains_dir.mkdir(parents=True)
    real_chain = pd.DataFrame(
        [
            {
                "code": "US.SPY240119C00100000", "strike": 100.0, "call_put": "CALL", "bid": 2.0, "ask": 2.1,
                "mid": 2.05, "last": 2.05, "iv": 0.19, "delta": 0.5, "gamma": 0.02, "theta": -0.03, "vega": 0.1,
                "open_interest": 500, "volume": 50, "dte": 14, "expiration": "2024-01-19",
            }
        ]
    )
    real_chain.to_csv(chains_dir / "2024-01-19_2024-01-05.csv", index=False)

    ds = data_loader.HistoricalDataSource(cache_dir=tmp_path)
    chain = ds.get_chain("SPY", expiration="2024-01-19", quote_date="2024-01-05")
    assert set(chain["source"]) == {"HISTORICAL"}
    assert ds.chain_source_counts["HISTORICAL"] == 1
    assert ds.chain_source_counts["MODELED"] == 0


# -- download_backtest_data (Moomoo prices + yfinance IV proxy backfill) --------


class FakeDownloadClient:
    """
    Duck-types the two MoomooClient methods download_backtest_data calls for the
    price side. Configurable per-code behavior so tests can simulate
    success/empty/failure without mocking the real moomoo SDK (that's covered
    in test_moomoo_client.py).
    """

    def __init__(self, kline_by_code=None, raise_for_codes=None, quota_raises=False):
        self.kline_by_code = kline_by_code or {}
        self.raise_for_codes = raise_for_codes or set()
        self.quota_raises = quota_raises
        self.requested_codes = []

    def request_history_kline(self, code, start=None, end=None, max_count=None):
        from gateway.moomoo_client import GatewayError

        self.requested_codes.append(code)
        if code in self.raise_for_codes:
            raise GatewayError(f"simulated failure for {code}")
        df = self.kline_by_code.get(code, pd.DataFrame(columns=["code", "time_key", "close"]))
        return df, None

    def get_history_kl_quota(self, get_detail=False):
        from gateway.moomoo_client import GatewayError

        if self.quota_raises:
            raise GatewayError("simulated quota-query failure")
        return {"used_quota": 5, "remain_quota": 995, "detail_list": []}


def _kline_df(code, dates, closes):
    return pd.DataFrame({"code": [code] * len(dates), "time_key": dates, "close": closes})


class FakeYfDownload:
    """
    Stand-in for yfinance.download(), shaped like the real thing (a
    MultiIndex-column DataFrame, levels ['Price', 'Ticker']) so
    _yf_close_to_iv_csv is exercised against realistic input, without any
    tests making a real network call to Yahoo Finance.
    """

    def __init__(self, data_by_symbol=None, raise_for_symbols=None):
        self.data_by_symbol = data_by_symbol or {}
        self.raise_for_symbols = raise_for_symbols or set()
        self.requested_symbols = []

    def __call__(self, symbol, start=None, end=None, progress=None):
        self.requested_symbols.append(symbol)
        if symbol in self.raise_for_symbols:
            raise RuntimeError(f"simulated yfinance failure for {symbol}")
        return self.data_by_symbol.get(symbol, pd.DataFrame())


def _yf_df(symbol, dates, closes):
    df = pd.DataFrame({"Close": closes}, index=pd.to_datetime(dates))
    df.index.name = "Date"
    df.columns = pd.MultiIndex.from_product([["Close"], [symbol]], names=["Price", "Ticker"])
    return df


def test_download_backtest_data_writes_price_and_iv_proxy_csvs(tmp_path, monkeypatch):
    client = FakeDownloadClient(
        kline_by_code={"US.SPY": _kline_df("US.SPY", ["2024-01-02", "2024-01-03"], [470.0, 472.5])}
    )
    fake_yf = FakeYfDownload(
        data_by_symbol={"^VIX": _yf_df("^VIX", ["2024-01-02", "2024-01-03"], [13.5, 14.0])}
    )
    monkeypatch.setattr("yfinance.download", fake_yf)

    logs = []
    results = data_loader.download_backtest_data(
        client, ["SPY"], "2024-01-01", "2024-01-05", cache_dir=tmp_path, log=logs.append
    )

    assert results == {"prices": {"SPY": "ok"}, "iv": {"SPY": "ok"}}
    assert fake_yf.requested_symbols == ["^VIX"]

    # bare-ticker filenames regardless of the "US."-prefixed code used for the Moomoo call
    price_df = pd.read_csv(tmp_path / "prices" / "SPY.csv")
    assert list(price_df.columns) == ["date", "close"]
    assert list(price_df["close"]) == [470.0, 472.5]

    iv_df = pd.read_csv(tmp_path / "iv" / "SPY.csv")
    assert list(iv_df.columns) == ["date", "iv"]
    assert iv_df["iv"].iloc[0] == pytest.approx(0.135)  # 13.5 / 100
    assert any("quota" in line for line in logs)
    assert any("yfinance" in line for line in logs)


def test_download_backtest_data_prefixes_bare_tickers_with_us_market_code(tmp_path, monkeypatch):
    client = FakeDownloadClient(
        kline_by_code={"US.SPY": _kline_df("US.SPY", ["2024-01-02"], [470.0])}
    )
    monkeypatch.setattr("yfinance.download", FakeYfDownload())  # SPY has an IV proxy entry; must not hit the real network

    data_loader.download_backtest_data(client, ["SPY"], "2024-01-01", "2024-01-05", cache_dir=tmp_path)

    # the Moomoo API call must use the market-qualified code...
    assert client.requested_codes[0] == "US.SPY"
    # ...but the cache file must still be named after the bare ticker
    assert (tmp_path / "prices" / "SPY.csv").exists()
    assert not (tmp_path / "prices" / "US.SPY.csv").exists()


def test_download_backtest_data_does_not_double_prefix_an_already_qualified_ticker(tmp_path):
    # "HK.00700" has no IV_PROXY_SYMBOL_MAP entry, so this never touches yfinance
    client = FakeDownloadClient(
        kline_by_code={"HK.00700": _kline_df("HK.00700", ["2024-01-02"], [300.0])}
    )
    data_loader.download_backtest_data(client, ["HK.00700"], "2024-01-01", "2024-01-05", cache_dir=tmp_path)

    assert client.requested_codes[0] == "HK.00700"  # not "US.HK.00700"


def test_download_backtest_data_skips_iv_for_ticker_without_proxy_mapping(tmp_path):
    # "XLE" has no IV_PROXY_SYMBOL_MAP entry (verified via live yfinance to return no
    # usable data — see the comment above the map), so this never touches yfinance either
    client = FakeDownloadClient(kline_by_code={"US.XLE": _kline_df("US.XLE", ["2024-01-02"], [85.0])})
    results = data_loader.download_backtest_data(client, ["XLE"], "2024-01-01", "2024-01-05", cache_dir=tmp_path)

    assert results["prices"]["XLE"] == "ok"
    assert results["iv"]["XLE"] == "skipped"
    assert not (tmp_path / "iv" / "XLE.csv").exists()


def test_download_backtest_data_handles_price_fetch_failure_without_crashing(tmp_path):
    # SPY's price fetch fails and `continue`s before ever reaching the IV proxy
    # step, and XLE has no IV proxy entry — so, again, no yfinance call here
    client = FakeDownloadClient(raise_for_codes={"US.SPY"})
    results = data_loader.download_backtest_data(client, ["SPY", "XLE"], "2024-01-01", "2024-01-05", cache_dir=tmp_path)

    assert results["prices"]["SPY"] == "failed"
    assert not (tmp_path / "prices" / "SPY.csv").exists()
    # a failure on one ticker must not stop the rest of the batch
    assert client.requested_codes[-1] == "US.XLE"


def test_download_backtest_data_handles_empty_kline(tmp_path, monkeypatch):
    monkeypatch.setattr("yfinance.download", FakeYfDownload())  # an empty price result still reaches the IV step
    client = FakeDownloadClient(kline_by_code={})  # every code returns an empty frame by default
    results = data_loader.download_backtest_data(client, ["SPY"], "2024-01-01", "2024-01-05", cache_dir=tmp_path)

    assert results["prices"]["SPY"] == "empty"
    assert not (tmp_path / "prices" / "SPY.csv").exists()


def test_download_backtest_data_continues_when_quota_query_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("yfinance.download", FakeYfDownload())
    client = FakeDownloadClient(
        kline_by_code={"US.SPY": _kline_df("US.SPY", ["2024-01-02"], [470.0])}, quota_raises=True
    )
    results = data_loader.download_backtest_data(client, ["SPY"], "2024-01-01", "2024-01-05", cache_dir=tmp_path)
    # quota logging is best-effort; a failure there must not block the actual download
    assert results["prices"]["SPY"] == "ok"


def test_download_backtest_data_respects_custom_iv_proxy_map(tmp_path, monkeypatch):
    client = FakeDownloadClient(kline_by_code={"US.XLE": _kline_df("US.XLE", ["2024-01-02"], [85.0])})
    fake_yf = FakeYfDownload(data_by_symbol={"^OVX": _yf_df("^OVX", ["2024-01-02"], [30.0])})
    monkeypatch.setattr("yfinance.download", fake_yf)

    results = data_loader.download_backtest_data(
        client, ["XLE"], "2024-01-01", "2024-01-05", cache_dir=tmp_path, iv_proxy_map={"XLE": "^OVX"}
    )
    assert results["iv"]["XLE"] == "ok"
    assert fake_yf.requested_symbols == ["^OVX"]
    iv_df = pd.read_csv(tmp_path / "iv" / "XLE.csv")
    assert iv_df["iv"].iloc[0] == pytest.approx(0.30)


def test_download_backtest_data_iv_proxy_handles_yfinance_failure_without_crashing(tmp_path, monkeypatch):
    client = FakeDownloadClient(kline_by_code={"US.SPY": _kline_df("US.SPY", ["2024-01-02"], [470.0])})
    fake_yf = FakeYfDownload(raise_for_symbols={"^VIX"})
    monkeypatch.setattr("yfinance.download", fake_yf)

    results = data_loader.download_backtest_data(client, ["SPY"], "2024-01-01", "2024-01-05", cache_dir=tmp_path)

    assert results["prices"]["SPY"] == "ok"  # a yfinance failure must not affect the (already-succeeded) price side
    assert results["iv"]["SPY"] == "failed"
    assert not (tmp_path / "iv" / "SPY.csv").exists()


def test_download_backtest_data_iv_proxy_handles_empty_yfinance_result(tmp_path, monkeypatch):
    client = FakeDownloadClient(kline_by_code={"US.SPY": _kline_df("US.SPY", ["2024-01-02"], [470.0])})
    monkeypatch.setattr("yfinance.download", FakeYfDownload())  # every symbol returns an empty frame by default

    results = data_loader.download_backtest_data(client, ["SPY"], "2024-01-01", "2024-01-05", cache_dir=tmp_path)

    assert results["iv"]["SPY"] == "empty"
    assert not (tmp_path / "iv" / "SPY.csv").exists()


def test_iv_proxy_symbol_map_values_are_all_yahoo_index_notation():
    assert all(code.startswith("^") for code in data_loader.IV_PROXY_SYMBOL_MAP.values())


def test_iv_proxy_symbol_map_only_includes_verified_working_tickers():
    # Deliberately excludes IWM/EEM/XLE/XLF/XLK/FXE — checked live against
    # yfinance and found to return empty, 404, or (^EVZ) silently stale data.
    assert set(data_loader.IV_PROXY_SYMBOL_MAP) == {"SPY", "QQQ", "GLD", "TLT"}


def test_to_moomoo_code_prefixes_bare_ticker():
    assert data_loader._to_moomoo_code("SPY") == "US.SPY"


def test_to_moomoo_code_leaves_already_qualified_code_untouched():
    assert data_loader._to_moomoo_code("US.VIX") == "US.VIX"
    assert data_loader._to_moomoo_code("HK.00700") == "HK.00700"


def test_yf_close_to_iv_csv_handles_multiindex_columns(tmp_path):
    df = _yf_df("^VIX", ["2024-01-02", "2024-01-03"], [13.5, 14.0])
    out_path = tmp_path / "iv" / "SPY.csv"
    n = data_loader._yf_close_to_iv_csv(df, out_path, scale=0.01)

    assert n == 2
    result = pd.read_csv(out_path)
    assert list(result.columns) == ["date", "iv"]
    assert result["iv"].iloc[0] == pytest.approx(0.135)
    assert result["iv"].iloc[1] == pytest.approx(0.14)


def test_yf_close_to_iv_csv_handles_flat_close_column(tmp_path):
    # defends against a yfinance version that returns flat (non-MultiIndex) columns
    df = pd.DataFrame({"Close": [13.5, 14.0]}, index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    out_path = tmp_path / "iv" / "SPY.csv"
    n = data_loader._yf_close_to_iv_csv(df, out_path, scale=0.01)

    assert n == 2
    result = pd.read_csv(out_path)
    assert result["iv"].iloc[0] == pytest.approx(0.135)
