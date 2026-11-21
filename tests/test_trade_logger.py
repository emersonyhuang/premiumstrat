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


# -- run_id -----------------------------------------------------------------------


def _record(logger, trade_id, run_id=None, mode="backtest", entry_ts="2025-01-01T00:00:00"):
    logger.record_entry(
        trade_id=trade_id, strategy="etf_premium", underlying="SPY", structure="short_strangle",
        entry_ts=entry_ts, expiration="2025-01-08", strikes=[1, 2],
        entry_iv=0.1, entry_delta=0.2, credit_received=100.0, mode=mode, run_id=run_id,
    )


def test_record_entry_defaults_run_id_to_null(logger):
    _record(logger, "t1")  # no run_id passed
    df = logger.get_trades()
    assert df.iloc[0]["run_id"] is None


def test_get_trades_filters_by_run_id(logger):
    _record(logger, "a1", run_id="runA")
    _record(logger, "a2", run_id="runA")
    _record(logger, "b1", run_id="runB")
    assert len(logger.get_trades(run_id="runA")) == 2
    assert len(logger.get_trades(run_id="runB")) == 1
    assert len(logger.get_trades()) == 3


def test_migration_adds_run_id_column_to_pre_existing_schema(tmp_path):
    db_path = tmp_path / "old_trades.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE trades (
            trade_id TEXT PRIMARY KEY, strategy TEXT NOT NULL, underlying TEXT NOT NULL,
            structure TEXT NOT NULL, entry_ts TEXT NOT NULL, expiration TEXT, strikes TEXT,
            entry_iv REAL, entry_delta REAL, credit_received REAL, exit_ts TEXT, exit_price REAL,
            exit_reason TEXT, realized_pnl REAL, size_multiplier REAL DEFAULT 1.0, bpr REAL DEFAULT 0.0,
            mode TEXT NOT NULL CHECK (mode IN ('backtest', 'paper'))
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

    tl = TradeLogger(db_path=db_path)
    try:
        df = tl.get_trades()
        assert df.iloc[0]["run_id"] is None  # pre-migration rows backfill to NULL, not a fabricated value
        _record(tl, "new1", run_id="run123")
        df2 = tl.get_trades(run_id="run123")
        assert len(df2) == 1
    finally:
        tl.close()


def test_get_run_ids_lists_distinct_runs_with_counts_and_date_range(logger):
    _record(logger, "a1", run_id="runA", entry_ts="2025-01-01T00:00:00")
    _record(logger, "a2", run_id="runA", entry_ts="2025-01-05T00:00:00")
    _record(logger, "b1", run_id="runB", entry_ts="2025-02-01T00:00:00")
    _record(logger, "p1", run_id=None, mode="paper", entry_ts="2025-03-01T00:00:00")  # excluded

    df = logger.get_run_ids()
    assert set(df["run_id"]) == {"runA", "runB"}
    row_a = df[df["run_id"] == "runA"].iloc[0]
    assert row_a["trade_count"] == 2
    assert row_a["earliest_entry"] == "2025-01-01T00:00:00"
    assert row_a["latest_entry"] == "2025-01-05T00:00:00"


def test_get_run_ids_filters_by_mode(logger):
    _record(logger, "a1", run_id="runA", mode="backtest")
    _record(logger, "b1", run_id="runB", mode="paper")
    assert set(logger.get_run_ids(mode="backtest")["run_id"]) == {"runA"}
    assert set(logger.get_run_ids(mode="paper")["run_id"]) == {"runB"}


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


# -- earnings_strategy_state (2026-08-30, cooldown-persistence fix) -----------------


def test_save_state_then_load_state_round_trip(logger):
    logger.save_state("XYZ", "recent_breach_cooldown", {"events_remaining": 3}, now_ts="2025-01-01")
    df = logger.load_state("recent_breach_cooldown")
    assert len(df) == 1
    assert df.iloc[0]["ticker"] == "XYZ"
    assert df.iloc[0]["created_at"] == "2025-01-01"
    assert df.iloc[0]["updated_at"] == "2025-01-01"


def test_save_state_upsert_updates_value_but_preserves_created_at(logger):
    logger.save_state("XYZ", "recent_breach_cooldown", {"events_remaining": 3}, now_ts="2025-01-01")
    logger.save_state("XYZ", "recent_breach_cooldown", {"events_remaining": 2}, now_ts="2025-01-02")
    df = logger.load_state("recent_breach_cooldown")
    assert len(df) == 1  # upsert, not a second row -- (ticker, state_type) is the primary key
    assert df.iloc[0]["created_at"] == "2025-01-01"  # unchanged across the update
    assert df.iloc[0]["updated_at"] == "2025-01-02"


def test_delete_state_removes_the_row(logger):
    logger.save_state("XYZ", "recent_breach_cooldown", {"events_remaining": 1}, now_ts="2025-01-01")
    logger.delete_state("XYZ", "recent_breach_cooldown")
    assert logger.load_state("recent_breach_cooldown").empty


def test_delete_state_on_a_missing_row_does_not_raise(logger):
    logger.delete_state("NEVER_EXISTED", "recent_breach_cooldown")  # must not raise


def test_load_state_filters_by_state_type(logger):
    logger.save_state("XYZ", "recent_breach_cooldown", {"events_remaining": 1}, now_ts="2025-01-01")
    logger.save_state("XYZ", "some_other_state_type", {"flag": True}, now_ts="2025-01-01")
    df = logger.load_state("recent_breach_cooldown")
    assert len(df) == 1
    assert df.iloc[0]["state_type"] == "recent_breach_cooldown"


def test_load_state_with_now_ts_excludes_expired_rows(logger):
    logger.save_state("XYZ", "t", {"v": 1}, now_ts="2025-01-01", expires_at="2025-01-05")
    logger.save_state("ABC", "t", {"v": 2}, now_ts="2025-01-01", expires_at=None)  # never expires
    df = logger.load_state("t", now_ts="2025-01-10")
    assert set(df["ticker"]) == {"ABC"}


def test_delete_expired_state_purges_across_all_state_types(logger):
    logger.save_state("XYZ", "t1", {"v": 1}, now_ts="2025-01-01", expires_at="2025-01-05")
    logger.save_state("ABC", "t2", {"v": 2}, now_ts="2025-01-01", expires_at="2025-01-05")
    logger.save_state("DEF", "t3", {"v": 3}, now_ts="2025-01-01", expires_at=None)
    deleted = logger.delete_expired_state(now_ts="2025-01-10")
    assert deleted == 2
    assert logger.load_state("t3").iloc[0]["ticker"] == "DEF"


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
