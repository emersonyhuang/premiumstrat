"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

All SMTP calls are exercised against a fake here — nothing in this test module
sends a real email.
"""
import pytest

from alerts.notifier import EmailNotifier, build_notifier_from_env
from risk.bankroll import Leg, TradeProposal


class FakeSMTP:
    sent = []  # class-level so the `with` block's instance and assertions can both see it

    def __init__(self, host, port, timeout=None):
        self.host = host
        self.port = port
        FakeSMTP.sent = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self):
        pass

    def login(self, user, password):
        self.user = user
        self.password = password

    def send_message(self, msg):
        FakeSMTP.sent.append(msg)


@pytest.fixture(autouse=True)
def patch_smtp(monkeypatch):
    monkeypatch.setattr("alerts.notifier.smtplib.SMTP", FakeSMTP)
    yield


def _notifier():
    return EmailNotifier(
        smtp_host="smtp.example.com", smtp_port=587, smtp_user="bot@example.com",
        smtp_password="secret", from_addr="bot@example.com", to_addr="me@example.com",
    )


def test_send_delivers_subject_and_body():
    notifier = _notifier()
    notifier.send("hello", "world")
    assert len(FakeSMTP.sent) == 1
    assert FakeSMTP.sent[0]["Subject"] == "hello"
    assert FakeSMTP.sent[0].get_content().strip() == "world"


def test_notify_entry_includes_trade_details():
    notifier = _notifier()
    proposal = TradeProposal(
        trade_id="t1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        underlying_price=500.0,
        legs=[Leg(call_put="CALL", side="SHORT", strike=520.0, qty=2), Leg(call_put="PUT", side="SHORT", strike=480.0, qty=2)],
        credit_received=800.0, size_multiplier=1.5, bpr=5000.0,
    )
    notifier.notify_entry(proposal, entry_ts="2025-01-01T00:00:00")

    msg = FakeSMTP.sent[0]
    assert "ENTERED SPY short_strangle" in msg["Subject"]
    body = msg.get_content()
    assert "t1" in body and "800.00" in body and "SHORT CALL 520.0" in body


def test_notify_exit_includes_pnl_in_subject():
    notifier = _notifier()
    notifier.notify_exit(trade_id="t1", underlying="SPY", exit_reason="stop_loss", realized_pnl=-250.5)

    msg = FakeSMTP.sent[0]
    assert "EXITED SPY (stop_loss) pnl=-250.50" in msg["Subject"]


def test_notify_crash_includes_traceback():
    notifier = _notifier()
    try:
        raise ValueError("boom")
    except ValueError as exc:
        notifier.notify_crash("daily cycle", exc)

    msg = FakeSMTP.sent[0]
    assert "DAEMON ERROR during daily cycle" in msg["Subject"]
    assert "ValueError: boom" in msg.get_content()


def test_notify_heartbeat_missed():
    notifier = _notifier()
    notifier.notify_heartbeat_missed(last_seen="2025-01-01T00:00:00", threshold_minutes=60)

    msg = FakeSMTP.sent[0]
    assert "HEARTBEAT MISSED" in msg["Subject"]
    assert "60 minutes" in msg.get_content()


# -- build_notifier_from_env ---------------------------------------------------


def test_build_notifier_from_env_returns_none_when_unconfigured(monkeypatch):
    monkeypatch.delenv("ALERT_SMTP_HOST", raising=False)
    monkeypatch.delenv("ALERT_EMAIL_TO", raising=False)
    assert build_notifier_from_env() is None


def test_build_notifier_from_env_builds_notifier_when_configured(monkeypatch):
    monkeypatch.setenv("ALERT_SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("ALERT_EMAIL_TO", "me@example.com")
    monkeypatch.setenv("ALERT_SMTP_USER", "bot@example.com")
    monkeypatch.setenv("ALERT_SMTP_PASSWORD", "secret")

    notifier = build_notifier_from_env()

    assert notifier is not None
    assert notifier.smtp_host == "smtp.example.com"
    assert notifier.to_addr == "me@example.com"
    assert notifier.from_addr == "bot@example.com"
