"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import sqlite3

import pytest

from journal.trade_logger import TradeLogger


@pytest.fixture
def logger(tmp_path):
    db_path = tmp_path / "trades.sqlite3"
    tl = TradeLogger(db_path=db_path)
    yield tl
    tl.close()


def test_record_entry_and_get_trades_round_trip(logger):
    logger.record_entry(
        trade_id="t1",
        strategy="etf_premium",
        underlying="SPY",
        structure="short_strangle",
        entry_ts="2025-07-01T15:45:00+00:00",
        expiration="2025-07-11",
        strikes=[500.0, 480.0],
        entry_iv=0.18,
        entry_delta=0.20,
        credit_received=250.0,
        mode="backtest",
    )
    df = logger.get_trades()
    assert len(df) == 1
    row = df.iloc[0]
    assert row["trade_id"] == "t1"
    assert row["underlying"] == "SPY"
    assert row["mode"] == "backtest"
    assert row["exit_ts"] is None
    assert row["size_multiplier"] == pytest.approx(1.0)  # default when not specified


def test_record_entry_persists_custom_size_multiplier(logger):
    logger.record_entry(
        trade_id="t1", strategy="etf_premium", underlying="SPY", structure="iron_condor",
        entry_ts="2025-07-01T15:45:00+00:00", expiration="2025-07-11", strikes=[500.0, 480.0],
        entry_iv=0.18, entry_delta=0.20, credit_received=250.0, mode="backtest", size_multiplier=2.5,
    )
    df = logger.get_trades()
    assert df.iloc[0]["size_multiplier"] == pytest.approx(2.5)


def test_migration_adds_size_multiplier_column_to_pre_existing_schema(tmp_path):
    db_path = tmp_path / "old_trades.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE trades (
            trade_id TEXT PRIMARY KEY, strategy TEXT NOT NULL, underlying TEXT NOT NULL,
            structure TEXT NOT NULL, entry_ts TEXT NOT NULL, expiration TEXT, strikes TEXT,
            entry_iv REAL, entry_delta REAL, credit_received REAL, exit_ts TEXT, exit_price REAL,
            exit_reason TEXT, realized_pnl REAL, mode TEXT NOT NULL CHECK (mode IN ('backtest', 'paper'))
        )
        """
    )
    conn.execute(
        """
        INSERT INTO trades (trade_id, strategy, underlying, structure, entry_ts, mode)
        VALUES ('old1', 'etf_premium', 'SPY', 'short_strangle', '2024-01-01T00:00:00', 'backtest')
        """
    )
    conn.commit()
    conn.close()

    # opening with the current TradeLogger must migrate the pre-existing file in place
    tl = TradeLogger(db_path=db_path)
    try:
        df = tl.get_trades()
        assert df.iloc[0]["trade_id"] == "old1"
        assert df.iloc[0]["size_multiplier"] == pytest.approx(1.0)  # backfilled by the column default

        tl.record_entry(
            trade_id="new1", strategy="etf_premium", underlying="QQQ", structure="short_strangle",
            entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[1, 2], entry_iv=0.1,
            entry_delta=0.2, credit_received=100.0, mode="backtest", size_multiplier=3.0,
        )
        df2 = tl.get_trades()
        assert set(df2["size_multiplier"]) == {1.0, 3.0}
    finally:
        tl.close()


def test_record_entry_rejects_invalid_mode(logger):
    with pytest.raises(ValueError):
        logger.record_entry(
            trade_id="t1",
            strategy="etf_premium",
            underlying="SPY",
            structure="short_strangle",
            entry_ts="2025-07-01T15:45:00+00:00",
            expiration="2025-07-11",
            strikes=[500.0, 480.0],
            entry_iv=0.18,
            entry_delta=0.20,
            credit_received=250.0,
            mode="live",
        )


def test_sqlite_check_constraint_rejects_live_mode_at_db_level(logger):
    with pytest.raises(sqlite3.IntegrityError):
        logger._conn.execute(
            """
            INSERT INTO trades (trade_id, strategy, underlying, structure, entry_ts, mode)
            VALUES ('t2', 'etf_premium', 'SPY', 'short_strangle', '2025-07-01T00:00:00', 'live')
            """
        )


def test_record_exit_updates_existing_trade(logger):
    logger.record_entry(
        trade_id="t1",
        strategy="etf_premium",
        underlying="SPY",
        structure="short_strangle",
        entry_ts="2025-07-01T15:45:00+00:00",
        expiration="2025-07-11",
        strikes=[500.0, 480.0],
        entry_iv=0.18,
        entry_delta=0.20,
        credit_received=250.0,
        mode="paper",
    )
    logger.record_exit(
        trade_id="t1",
        exit_ts="2025-07-08T20:00:00+00:00",
        exit_price=100.0,
        exit_reason="profit_target",
        realized_pnl=150.0,
    )
    df = logger.get_trades()
    row = df.iloc[0]
    assert row["exit_reason"] == "profit_target"
    assert row["realized_pnl"] == 150.0


def test_record_exit_unknown_trade_id_raises(logger):
    with pytest.raises(KeyError):
        logger.record_exit(
            trade_id="does-not-exist",
            exit_ts="2025-07-08T20:00:00+00:00",
            exit_price=100.0,
            exit_reason="profit_target",
            realized_pnl=150.0,
        )


def test_get_trades_filters_by_mode(logger):
    logger.record_entry(
        trade_id="bt1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[1, 2],
        entry_iv=0.1, entry_delta=0.2, credit_received=100.0, mode="backtest",
    )
    logger.record_entry(
        trade_id="pp1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[1, 2],
        entry_iv=0.1, entry_delta=0.2, credit_received=100.0, mode="paper",
    )
    assert len(logger.get_trades(mode="backtest")) == 1
    assert len(logger.get_trades(mode="paper")) == 1
    assert len(logger.get_trades()) == 2


def test_record_decision_and_get_decisions(logger):
    logger.record_decision(
        decision_type="size",
        inputs={"risk": 100.0, "risk_pct": 0.02},
        outcome="approved",
        mode="backtest",
        ts="2025-01-01T00:00:00",
        trade_id="t1",
    )
    df = logger.get_decisions()
    assert len(df) == 1
    assert df.iloc[0]["decision_type"] == "size"
    assert df.iloc[0]["outcome"] == "approved"


def test_record_decision_rejects_invalid_mode(logger):
    with pytest.raises(ValueError):
        logger.record_decision(
            decision_type="size", inputs={}, outcome="approved", mode="live", ts="2025-01-01T00:00:00"
        )


def test_export_trades_csv(logger, tmp_path):
    logger.record_entry(
        trade_id="t1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[1, 2],
        entry_iv=0.1, entry_delta=0.2, credit_received=100.0, mode="backtest",
    )
    out_path = tmp_path / "export.csv"
    logger.export_trades_csv(out_path)
    content = out_path.read_text()
    assert "trade_id" in content
    assert "t1" in content
