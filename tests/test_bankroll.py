"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import pytest

import config
from journal.trade_logger import TradeLogger
from risk import bankroll
from risk.bankroll import Leg, RiskDecision, TradeProposal


@pytest.fixture
def logger(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    yield tl
    tl.close()


def _strangle_legs():
    return [
        Leg(call_put="CALL", side="SHORT", strike=520.0, qty=1),
        Leg(call_put="PUT", side="SHORT", strike=480.0, qty=1),
    ]


# -- stress_loss / position_risk --------------------------------------------


def test_stress_loss_zero_when_stress_moves_dont_breach_strikes():
    legs = _strangle_legs()
    # underlying at 500, 1-stdev move of $5, stress uses config.STRESS_STDEV_MOVE (2 by default)
    # so stress prices are 500 +/- 10 = 490 / 510, both inside the short strikes [480, 520]
    loss = bankroll.stress_loss(legs, underlying_price=500.0, stdev_move=5.0, n_stdev=2)
    assert loss == 0.0


def test_stress_loss_positive_when_stress_move_breaches_short_call():
    legs = _strangle_legs()
    # stdev_move=15, n=2 -> stress prices 500 +/- 30 = 470 / 530; 530 breaches the 520 short call
    loss = bankroll.stress_loss(legs, underlying_price=500.0, stdev_move=15.0, n_stdev=2)
    assert loss == pytest.approx((530.0 - 520.0) * 100.0)


def test_position_risk_undefined_risk_nets_credit_received():
    legs = _strangle_legs()
    proposal = TradeProposal(
        trade_id="t1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        underlying_price=500.0, legs=legs, credit_received=800.0, stdev_move=15.0,
    )
    stress = bankroll.stress_loss(legs, 500.0, 15.0)
    risk = bankroll.position_risk(proposal)
    assert risk == pytest.approx(max(stress - 800.0, 0.0))


def test_position_risk_floors_at_zero_when_credit_exceeds_stress_loss():
    legs = _strangle_legs()
    proposal = TradeProposal(
        trade_id="t1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        underlying_price=500.0, legs=legs, credit_received=1_000_000.0, stdev_move=15.0,
    )
    assert bankroll.position_risk(proposal) == 0.0


def test_position_risk_uses_max_theoretical_loss_for_defined_risk_structures():
    proposal = TradeProposal(
        trade_id="t1", strategy="earnings_premium", underlying="XYZ", structure="long_straddle",
        underlying_price=100.0, legs=[], credit_received=0.0, max_theoretical_loss=350.0,
    )
    assert bankroll.position_risk(proposal) == 350.0


# -- max_contracts_within_risk -------------------------------------------------


def test_max_contracts_within_risk_basic():
    # budget = 100_000 * 0.03 = 3000; single_contract_risk = 800 -> floor(3000/800) = 3
    assert bankroll.max_contracts_within_risk(single_contract_risk=800.0, net_liq=100_000.0) == 3


def test_max_contracts_within_risk_zero_when_risk_nonpositive():
    assert bankroll.max_contracts_within_risk(single_contract_risk=0.0, net_liq=100_000.0) == 0
    assert bankroll.max_contracts_within_risk(single_contract_risk=-5.0, net_liq=100_000.0) == 0


# -- check_trade_risk rejection paths -----------------------------------------


def test_check_trade_risk_approves_when_within_caps(logger):
    proposal = TradeProposal(
        trade_id="t1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        underlying_price=500.0, legs=_strangle_legs(), credit_received=800.0, stdev_move=5.0,
    )
    decision = bankroll.check_trade_risk(proposal, net_liq=1_000_000.0, portfolio_open_risk=0.0, logger=logger, mode="backtest")
    assert decision.approved is True
    assert decision.reason is None

    logged = logger.get_decisions()
    assert len(logged) == 1
    assert logged.iloc[0]["outcome"] == "approved"


def test_check_trade_risk_rejects_when_single_trade_risk_too_high(logger):
    proposal = TradeProposal(
        trade_id="t1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        underlying_price=500.0, legs=_strangle_legs(), credit_received=100.0, stdev_move=15.0,
    )
    # small net_liq makes even a modest risk breach 3%
    decision = bankroll.check_trade_risk(proposal, net_liq=10_000.0, portfolio_open_risk=0.0, logger=logger, mode="backtest")
    assert decision.approved is False
    assert "max_risk_per_trade_pct" in decision.reason

    logged = logger.get_decisions()
    assert logged.iloc[0]["outcome"].startswith("rejected")


def test_check_trade_risk_rejects_when_portfolio_cap_breached_even_if_trade_ok(logger):
    # stress prices 500 +/- 30 = 470/530; 530 breaches the 520 short call by $10/share,
    # i.e. $1000 stress loss, netted against $800 credit -> risk = $200 (0.02% of a
    # $1M book, comfortably under the 3% per-trade cap on its own).
    proposal = TradeProposal(
        trade_id="t1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        underlying_price=500.0, legs=_strangle_legs(), credit_received=800.0, stdev_move=15.0,
    )
    net_liq = 1_000_000.0
    # portfolio is already at 49.99% allocated; adding this trade's $200 of risk
    # tips total allocation just over the 50% portfolio cap.
    already_open = net_liq * 0.4999
    decision = bankroll.check_trade_risk(proposal, net_liq=net_liq, portfolio_open_risk=already_open, logger=logger, mode="backtest")
    assert decision.risk_pct <= config.MAX_RISK_PER_TRADE_PCT
    assert decision.approved is False
    assert "max_portfolio_allocation_pct" in decision.reason


def test_check_trade_risk_works_without_a_logger():
    proposal = TradeProposal(
        trade_id="t1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        underlying_price=500.0, legs=_strangle_legs(), credit_received=800.0, stdev_move=5.0,
    )
    decision = bankroll.check_trade_risk(proposal, net_liq=1_000_000.0, portfolio_open_risk=0.0)
    assert isinstance(decision, RiskDecision)


# -- stop-loss / profit-target rules -------------------------------------------


def test_check_credit_stop_loss_triggers_at_multiple_of_credit():
    assert bankroll.check_credit_stop_loss(credit_received=200.0, cost_to_close=400.0) is True
    assert bankroll.check_credit_stop_loss(credit_received=200.0, cost_to_close=399.0) is False


def test_check_spread_stop_loss_triggers_at_pct_decay():
    assert bankroll.check_spread_stop_loss(entry_debit=100.0, current_value=39.0) is True  # 61% decay
    assert bankroll.check_spread_stop_loss(entry_debit=100.0, current_value=41.0) is False  # 59% decay


def test_check_spread_stop_loss_handles_zero_entry_debit():
    assert bankroll.check_spread_stop_loss(entry_debit=0.0, current_value=0.0) is False


def test_check_profit_target_triggers_at_pct_of_max_credit():
    # default PROFIT_TARGET_PCT_OF_MAX_CREDIT = 0.60
    assert bankroll.check_profit_target(credit_received=200.0, cost_to_close=79.0) is True  # 60.5% captured
    assert bankroll.check_profit_target(credit_received=200.0, cost_to_close=81.0) is False  # 59.5% captured


def test_evaluate_exit_credit_structure_stop_loss_branch(logger):
    reason = bankroll.evaluate_exit(
        trade_id="t1", structure="short_strangle", credit_received=200.0, cost_to_close=500.0,
        logger=logger, mode="backtest",
    )
    assert reason == "stop_loss"
    logged = logger.get_decisions()
    assert logged.iloc[0]["decision_type"] == "stop_loss"


def test_evaluate_exit_credit_structure_profit_target_branch(logger):
    reason = bankroll.evaluate_exit(
        trade_id="t1", structure="short_straddle", credit_received=200.0, cost_to_close=50.0,
        logger=logger, mode="backtest",
    )
    assert reason == "profit_target"


def test_evaluate_exit_credit_structure_no_trigger_returns_none(logger):
    reason = bankroll.evaluate_exit(
        trade_id="t1", structure="short_strangle", credit_received=200.0, cost_to_close=150.0,
        logger=logger, mode="backtest",
    )
    assert reason is None
    assert logger.get_decisions().empty


def test_evaluate_exit_iron_condor_is_treated_as_credit_structure(logger):
    # a defined-risk iron condor is still a net-credit structure -- the wings
    # only cap max loss, they don't change the stop-loss/profit-target rules
    reason = bankroll.evaluate_exit(
        trade_id="t1", structure="iron_condor", credit_received=200.0, cost_to_close=500.0,
        logger=logger, mode="backtest",
    )
    assert reason == "stop_loss"


def test_evaluate_exit_debit_structure_requires_entry_debit():
    with pytest.raises(ValueError):
        bankroll.evaluate_exit(
            trade_id="t1", structure="long_straddle", credit_received=0.0, cost_to_close=10.0,
        )


def test_evaluate_exit_debit_structure_stop_loss_branch():
    reason = bankroll.evaluate_exit(
        trade_id="t1", structure="long_straddle", credit_received=0.0, cost_to_close=39.0, entry_debit=100.0,
    )
    assert reason == "stop_loss"
