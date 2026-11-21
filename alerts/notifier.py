"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Email alerting for unattended paper-trading runs (see alpha_bot_engine.py's
`paper daemon` command). Two kinds of alert:

  - Per-trade: EmailNotifier.notify_entry/notify_exit, wired into
    execution/order_router.py's PaperEngine -- fires in addition to (never
    instead of) the existing SQLite trade journal, which stays the durable
    record of truth. An alert failure (bad credentials, no network) is always
    caught and logged by the caller, never allowed to abort a real trade --
    see PaperEngine.enter_trade/exit_trade's try/except around notifier calls.
  - Crash/heartbeat: notify_crash, called from the daemon's top-level
    exception handler, and scripts/check_heartbeat.py, called on a separate
    OS-level schedule (see README.md) to catch the case where the whole
    process dies silently rather than raising into the daemon's own handler.

Uses stdlib smtplib only -- no third-party email service, no cost. All
credentials come from environment variables (see .env.example's ALERT_*
entries), same pattern as gateway/moomoo_client.py and gateway/ibkr_client.py.
"""
from __future__ import annotations

import logging
import os
import smtplib
from email.message import EmailMessage

logger = logging.getLogger(__name__)


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        logger.warning("python-dotenv not installed; relying on process environment only")


class EmailNotifier:
    def __init__(
        self,
        smtp_host: str,
        smtp_port: int,
        smtp_user: str,
        smtp_password: str,
        from_addr: str,
        to_addr: str,
    ):
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.smtp_user = smtp_user
        self.smtp_password = smtp_password
        self.from_addr = from_addr
        self.to_addr = to_addr

    def send(self, subject: str, body: str) -> None:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self.from_addr
        msg["To"] = self.to_addr
        msg.set_content(body)

        with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=15) as smtp:
            smtp.starttls()
            smtp.login(self.smtp_user, self.smtp_password)
            smtp.send_message(msg)

    # -- per-trade alerts (called from execution/order_router.py) ---------------

    def notify_entry(self, proposal, entry_ts: str) -> None:
        legs = "\n".join(f"  {leg.side} {leg.call_put} {leg.strike}" for leg in proposal.legs)
        self.send(
            subject=f"[alpha_bot paper] ENTERED {proposal.underlying} {proposal.structure}",
            body=(
                f"trade_id: {proposal.trade_id}\n"
                f"entry_ts: {entry_ts}\n"
                f"underlying: {proposal.underlying}\n"
                f"structure: {proposal.structure}\n"
                f"credit_received: {proposal.credit_received:.2f}\n"
                f"size_multiplier: {proposal.size_multiplier:.2f}\n"
                f"bpr: {proposal.bpr:.2f}\n"
                f"legs:\n{legs}\n"
            ),
        )

    def notify_exit(self, trade_id: str, underlying: str | None, exit_reason: str, realized_pnl: float) -> None:
        self.send(
            subject=f"[alpha_bot paper] EXITED {underlying or trade_id} ({exit_reason}) pnl={realized_pnl:.2f}",
            body=(
                f"trade_id: {trade_id}\n"
                f"underlying: {underlying}\n"
                f"exit_reason: {exit_reason}\n"
                f"realized_pnl: {realized_pnl:.2f}\n"
            ),
        )

    # -- crash / heartbeat alerts (called from alpha_bot_engine.py's daemon) ----

    def notify_crash(self, context: str, exc: BaseException) -> None:
        import traceback

        self.send(
            subject=f"[alpha_bot paper] DAEMON ERROR during {context}",
            body=f"{context} raised:\n\n{''.join(traceback.format_exception(exc))}",
        )

    def notify_heartbeat_missed(self, last_seen: str, threshold_minutes: int) -> None:
        self.send(
            subject="[alpha_bot paper] DAEMON HEARTBEAT MISSED — may be down",
            body=(
                f"The paper-trading daemon's heartbeat file was last updated at {last_seen}, "
                f"more than {threshold_minutes} minutes ago. It may have crashed, hung, or the "
                f"host may be off. Check the daemon process and its log."
            ),
        )


def build_notifier_from_env() -> EmailNotifier | None:
    """
    Returns None (alerting disabled) if ALERT_SMTP_HOST or ALERT_EMAIL_TO
    aren't set, logging a one-time warning -- callers (PaperEngine,
    `paper daemon`) already treat a None notifier as "off", so this is safe
    to call unconditionally and just pass the result straight through.
    """
    _load_env()
    # `.env.example`'s optional ALERT_* fields are blank placeholders -- once a
    # real .env exists (as it now must, for the IBKR/Finnhub/Alpha Vantage
    # keys), python-dotenv sets each blank line to a literal '' in os.environ.
    # os.environ.get(key, default) only falls back when the key is ABSENT, not
    # when it's present-but-empty, so every optional field below reads via
    # `os.environ.get(key) or default` instead -- '' and None both mean "not
    # configured, use the fallback" here.
    smtp_host = os.environ.get("ALERT_SMTP_HOST")
    to_addr = os.environ.get("ALERT_EMAIL_TO")
    if not smtp_host or not to_addr:
        logger.warning(
            "ALERT_SMTP_HOST/ALERT_EMAIL_TO not set -- email alerting is disabled for this run "
            "(trades and crashes will still be written to the trade journal/log, just not emailed)"
        )
        return None

    smtp_user = os.environ.get("ALERT_SMTP_USER") or to_addr
    return EmailNotifier(
        smtp_host=smtp_host,
        smtp_port=int(os.environ.get("ALERT_SMTP_PORT") or "587"),
        smtp_user=smtp_user,
        smtp_password=os.environ.get("ALERT_SMTP_PASSWORD") or "",
        from_addr=os.environ.get("ALERT_EMAIL_FROM") or smtp_user,
        to_addr=to_addr,
    )
