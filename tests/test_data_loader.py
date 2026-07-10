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
