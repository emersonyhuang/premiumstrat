"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import pandas as pd
import pytest

import config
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


def test_load_price_ohlc_history_missing_file_returns_none(tmp_path):
    assert data_loader.load_price_ohlc_history("NOPE", cache_dir=tmp_path) is None


def test_load_price_ohlc_history_close_only_file_returns_none(tmp_path):
    # A close-only cache (e.g. written by an older ingest, or a non-OHLC data
    # source) has no open/high/low columns -- must degrade to None, not raise.
    dates = pd.bdate_range("2024-01-02", periods=5)
    _write_price_csv(tmp_path, "SPY", dates, [500, 501, 499, 502, 503])
    assert data_loader.load_price_ohlc_history("SPY", cache_dir=tmp_path) is None


def test_load_price_ohlc_history_round_trip(tmp_path):
    path = tmp_path / "prices"
    path.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2024-01-02", periods=3)
    pd.DataFrame({
        "date": dates, "open": [500, 502, 501], "high": [503, 504, 502],
        "low": [499, 501, 499], "close": [501, 501.5, 500.5],
    }).to_csv(path / "SPY.csv", index=False)

    df = data_loader.load_price_ohlc_history("SPY", cache_dir=tmp_path)
    assert list(df.columns) == ["open", "high", "low", "close"]
    assert df.index.is_monotonic_increasing
    assert df["open"].iloc[0] == 500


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


def test_historical_data_source_get_spot_tolerates_small_gap(tmp_path):
    # a normal holiday-adjacent weekend gap (a few calendar days) must NOT trip
    # the staleness check -- only genuinely out-of-range queries should
    dates = pd.bdate_range("2024-01-02", periods=10)
    closes = [100 + i for i in range(10)]
    _write_price_csv(tmp_path, "SPY", dates, closes)

    ds = data_loader.HistoricalDataSource(cache_dir=tmp_path)
    query_date = dates[-1] + pd.Timedelta(days=3)  # e.g. querying the following Monday
    spot = ds.get_spot("SPY", quote_date=query_date)
    assert spot == closes[-1]


def test_historical_data_source_get_spot_raises_on_stale_query(tmp_path):
    # This is the exact incident that motivated MAX_STALE_LOOKUP_DAYS
    # (live-verified 2026-07-28): querying a date far past the cache's real
    # coverage must error, not silently return a frozen price as though it
    # were current -- that fabricated $364,901 of one real backtest's PnL.
    dates = pd.bdate_range("2024-01-02", periods=10)
    closes = [100 + i for i in range(10)]
    _write_price_csv(tmp_path, "SPY", dates, closes)

    ds = data_loader.HistoricalDataSource(cache_dir=tmp_path)
    far_future = dates[-1] + pd.Timedelta(days=config.MAX_STALE_LOOKUP_DAYS + 1)
    with pytest.raises(data_loader.DataNotFoundError, match="stale"):
        ds.get_spot("SPY", quote_date=far_future)


def test_historical_data_source_get_chain_iv_lookup_raises_on_stale_query(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=10)
    _write_price_csv(tmp_path, "SPY", dates, [100.0] * 10)
    _write_iv_csv(tmp_path, "SPY", dates, [0.20] * 10)

    ds = data_loader.HistoricalDataSource(cache_dir=tmp_path)
    far_future = dates[-1] + pd.Timedelta(days=config.MAX_STALE_LOOKUP_DAYS + 1)
    with pytest.raises(data_loader.DataNotFoundError, match="stale"):
        ds.get_chain("SPY", expiration="2024-06-01", quote_date=far_future, strikes=[100.0])


def test_historical_data_source_get_price_ohlc_returns_none_for_close_only_cache(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=5)
    _write_price_csv(tmp_path, "SPY", dates, [500, 501, 499, 502, 503])
    ds = data_loader.HistoricalDataSource(cache_dir=tmp_path)
    assert ds.get_price_ohlc("SPY") is None


def test_historical_data_source_get_price_ohlc_returns_dataframe_when_present(tmp_path):
    path = tmp_path / "prices"
    path.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2024-01-02", periods=3)
    pd.DataFrame({
        "date": dates, "open": [500, 502, 501], "high": [503, 504, 502],
        "low": [499, 501, 499], "close": [501, 501.5, 500.5],
    }).to_csv(path / "SPY.csv", index=False)

    ds = data_loader.HistoricalDataSource(cache_dir=tmp_path)
    ohlc = ds.get_price_ohlc("SPY")
    assert list(ohlc.columns) == ["open", "high", "low", "close"]
    assert ohlc["close"].iloc[-1] == 500.5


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


# -- ingest_ibkr_output (scripts/download_ibkr_data.py output -> internal cache) --


def _write_ibkr_output_csv(output_dir, ticker, dates, opens, highs, lows, closes, volumes, ivs):
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {"Date": dates, "Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": volumes, "IV": ivs}
    )
    df.to_csv(output_dir / f"{ticker}_daily_data_2021_2025.csv", index=False)


def test_ingest_ibkr_output_splits_into_price_and_iv_cache_files(tmp_path):
    ibkr_dir = tmp_path / "output"
    cache_dir = tmp_path / "cache"
    dates = ["2024-01-02", "2024-01-03"]
    _write_ibkr_output_csv(
        ibkr_dir, "SPY", dates, opens=[469, 471], highs=[472, 473], lows=[468, 470],
        closes=[470.0, 472.5], volumes=[1000, 1100], ivs=[0.18, 0.19],
    )

    logs = []
    results = data_loader.ingest_ibkr_output(ibkr_dir, ["SPY"], cache_dir=cache_dir, log=logs.append)

    assert results == {"prices": {"SPY": "ok"}, "iv": {"SPY": "ok"}}
    price_df = pd.read_csv(cache_dir / "prices" / "SPY.csv")
    assert list(price_df.columns) == ["date", "open", "high", "low", "close"]
    assert list(price_df["close"]) == [470.0, 472.5]
    assert list(price_df["open"]) == [469.0, 471.0]

    iv_df = pd.read_csv(cache_dir / "iv" / "SPY.csv")
    assert list(iv_df.columns) == ["date", "iv"]
    assert list(iv_df["iv"]) == [0.18, 0.19]
    assert any("SPY" in line for line in logs)


def test_ingest_ibkr_output_reports_missing_when_source_file_absent(tmp_path):
    results = data_loader.ingest_ibkr_output(tmp_path / "output", ["SPY"], cache_dir=tmp_path / "cache")
    assert results == {"prices": {"SPY": "missing"}, "iv": {"SPY": "missing"}}
    assert not (tmp_path / "cache" / "prices" / "SPY.csv").exists()


def test_ingest_ibkr_output_reports_empty_for_zero_row_source_file(tmp_path):
    ibkr_dir = tmp_path / "output"
    ibkr_dir.mkdir(parents=True)
    pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume", "IV"]).to_csv(
        ibkr_dir / "SPY_daily_data_2021_2025.csv", index=False
    )
    results = data_loader.ingest_ibkr_output(ibkr_dir, ["SPY"], cache_dir=tmp_path / "cache")
    assert results == {"prices": {"SPY": "empty"}, "iv": {"SPY": "empty"}}


def test_ingest_ibkr_output_handles_multiple_tickers_independently(tmp_path):
    ibkr_dir = tmp_path / "output"
    cache_dir = tmp_path / "cache"
    _write_ibkr_output_csv(
        ibkr_dir, "SPY", ["2024-01-02"], opens=[469], highs=[472], lows=[468],
        closes=[470.0], volumes=[1000], ivs=[0.18],
    )
    # QQQ has no source file at all

    results = data_loader.ingest_ibkr_output(ibkr_dir, ["SPY", "QQQ"], cache_dir=cache_dir)
    assert results["prices"]["SPY"] == "ok"
    assert results["prices"]["QQQ"] == "missing"
    assert (cache_dir / "prices" / "SPY.csv").exists()
    assert not (cache_dir / "prices" / "QQQ.csv").exists()


def test_ingest_ibkr_output_deduplicates_and_sorts_by_date(tmp_path):
    ibkr_dir = tmp_path / "output"
    cache_dir = tmp_path / "cache"
    # out of order, with a duplicate date
    _write_ibkr_output_csv(
        ibkr_dir, "SPY", ["2024-01-03", "2024-01-02", "2024-01-02"],
        opens=[471, 469, 469], highs=[473, 472, 472], lows=[470, 468, 468],
        closes=[472.5, 470.0, 470.0], volumes=[1100, 1000, 1000], ivs=[0.19, 0.18, 0.18],
    )
    data_loader.ingest_ibkr_output(ibkr_dir, ["SPY"], cache_dir=cache_dir)
    price_df = pd.read_csv(cache_dir / "prices" / "SPY.csv")
    assert list(price_df["date"]) == ["2024-01-02", "2024-01-03"]
    assert len(price_df) == 2


# -- validate_universe_ingestion (dry-run ingestion check) -----------------------


def _realistic_closes(n=60, start_price=100.0, daily_sigma=0.0126, seed=1):
    # daily_sigma ~= 0.20 / sqrt(252) -- a random walk whose realized vol lands
    # near 0.20, so a "healthy" IV~0.20 fixture doesn't get flagged as a scale
    # mismatch against RV computed from an unrealistically flat price series
    import numpy as np

    rng = np.random.default_rng(seed)
    log_rets = rng.normal(0.0, daily_sigma, n)
    return list(start_price * np.exp(np.cumsum(log_rets)))


def _iv_rv_setup(tmp_path, tickers, price_closes=None, iv_level=None):
    """Writes price+IV cache CSVs for `tickers` (a list of ticker strings) --
    availability of ingested data, not any proxy-map membership, is what
    validate_universe_ingestion actually gates on."""
    dates = pd.bdate_range("2024-01-02", periods=60)
    closes = price_closes if price_closes is not None else _realistic_closes()
    for ticker in tickers:
        _write_price_csv(tmp_path, ticker, dates, closes)
        level = iv_level if iv_level is not None else 0.20
        _write_iv_csv(tmp_path, ticker, dates, [level] * 60)
    return data_loader.HistoricalDataSource(cache_dir=tmp_path), dates


def test_validate_universe_ingestion_passes_for_healthy_same_scale_data(tmp_path):
    ds, dates = _iv_rv_setup(tmp_path, ["SPY"], iv_level=0.20)
    report = data_loader.validate_universe_ingestion(ds, ["SPY"], as_of_date=dates[-1])
    row = report.iloc[0]
    assert row["status"] == "PASS"
    assert row["iv"] == pytest.approx(0.20)
    assert row["rv"] > 0


def test_validate_universe_ingestion_skips_ticker_with_no_ingested_data(tmp_path):
    ds = data_loader.HistoricalDataSource(cache_dir=tmp_path)  # no CSVs written for IWM at all
    report = data_loader.validate_universe_ingestion(ds, ["IWM"])
    row = report.iloc[0]
    assert row["status"] == "SKIPPED"
    assert "no ingested price/IV data" in row["reason"]


def test_validate_universe_ingestion_fails_on_corrupt_price_file(tmp_path):
    # a malformed CSV (missing the expected "close" column) is a genuinely
    # broken ingestion -- distinct from "nothing ingested at all" (SKIPPED,
    # which is what a missing file -- DataNotFoundError -- maps to instead)
    path = tmp_path / "prices"
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": ["2024-01-02"], "wrong_column": [470.0]}).to_csv(path / "SPY.csv", index=False)
    _write_iv_csv(tmp_path, "SPY", pd.bdate_range("2024-01-02", periods=5), [0.2] * 5)

    ds = data_loader.HistoricalDataSource(cache_dir=tmp_path)
    report = data_loader.validate_universe_ingestion(ds, ["SPY"])
    row = report.iloc[0]
    assert row["status"] == "FAIL"
    assert "could not load" in row["reason"]


def test_validate_universe_ingestion_fails_on_non_positive_iv(tmp_path):
    ds, dates = _iv_rv_setup(tmp_path, ["SPY"], iv_level=0.0)
    report = data_loader.validate_universe_ingestion(ds, ["SPY"], as_of_date=dates[-1])
    row = report.iloc[0]
    assert row["status"] == "FAIL"
    assert "must be > 0" in row["reason"]


def test_validate_universe_ingestion_fails_on_implausible_absolute_value(tmp_path):
    # e.g. a raw VIX-style reading (18.5) never divided by 100
    ds, dates = _iv_rv_setup(tmp_path, ["SPY"], iv_level=18.5)
    report = data_loader.validate_universe_ingestion(ds, ["SPY"], as_of_date=dates[-1])
    row = report.iloc[0]
    assert row["status"] == "FAIL"
    assert "implausible" in row["reason"]


def test_validate_universe_ingestion_fails_on_iv_rv_scale_mismatch(tmp_path):
    # exactly the reported TLT/^MOVE-class bug: IV individually plausible
    # (well under the 5.0 implausibility cap) but wildly out of scale versus
    # RV computed from the same ticker's own quiet price history
    ds, dates = _iv_rv_setup(
        tmp_path, ["TLT"],
        price_closes=[100.0 + 0.001 * i for i in range(60)],  # very quiet -> tiny RV
        iv_level=1.2,  # plausible in isolation (< 5.0), but ~100x+ the resulting RV
    )
    report = data_loader.validate_universe_ingestion(ds, ["TLT"], as_of_date=dates[-1])
    row = report.iloc[0]
    assert row["status"] == "FAIL"
    assert "scale mismatch" in row["reason"]


def test_validate_universe_ingestion_reports_multiple_tickers_independently(tmp_path):
    ds, dates = _iv_rv_setup(tmp_path, ["SPY", "QQQ"], iv_level=0.20)
    report = data_loader.validate_universe_ingestion(ds, ["SPY", "QQQ", "IWM"], as_of_date=dates[-1])
    assert list(report["ticker"]) == ["SPY", "QQQ", "IWM"]
    assert set(report[report["ticker"].isin(["SPY", "QQQ"])]["status"]) == {"PASS"}
    assert report[report["ticker"] == "IWM"].iloc[0]["status"] == "SKIPPED"
