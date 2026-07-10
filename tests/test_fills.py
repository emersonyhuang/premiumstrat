"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import pytest

from backtest import fills


def test_simulate_fill_buy_pays_up_from_mid():
    price = fills.simulate_fill(mid_price=10.0, side="BUY", slippage_pct=0.02)
    assert price == pytest.approx(10.20)


def test_simulate_fill_sell_receives_down_from_mid():
    price = fills.simulate_fill(mid_price=10.0, side="SELL", slippage_pct=0.02)
    assert price == pytest.approx(9.80)


def test_simulate_fill_never_negative():
    price = fills.simulate_fill(mid_price=0.01, side="SELL", slippage_pct=0.5)
    assert price >= 0.0


def test_simulate_fill_rejects_unknown_side():
    with pytest.raises(ValueError):
        fills.simulate_fill(mid_price=10.0, side="HOLD")


def test_simulate_expiration_settlement_short_call_itm_loses():
    pnl = fills.simulate_expiration_settlement(
        strike=500.0, call_put="CALL", side="SHORT", underlying_price_at_expiration=520.0, qty=1
    )
    assert pnl == pytest.approx(-2000.0)  # (520-500)*100


def test_simulate_expiration_settlement_short_put_otm_expires_worthless():
    pnl = fills.simulate_expiration_settlement(
        strike=480.0, call_put="PUT", side="SHORT", underlying_price_at_expiration=500.0, qty=1
    )
    assert pnl == 0.0


def test_simulate_expiration_settlement_long_call_itm_gains():
    pnl = fills.simulate_expiration_settlement(
        strike=500.0, call_put="CALL", side="LONG", underlying_price_at_expiration=520.0, qty=2
    )
    assert pnl == pytest.approx(4000.0)  # (520-500)*100*2
