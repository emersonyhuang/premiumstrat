"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Covers scripts/download_earnings_calendar_forward.py's retry/graceful-
degradation logic (added 2026-08-31 after a real, live, repeated Finnhub 503
produced an unhandled traceback -- and a fresh copy of it -- on every one of
this project's ~15-minute scheduled polls for hours, pure log/monitor noise
once the cause was already understood). Not a full test of the script's
calendar-parsing logic (rows_from_calendar already has straightforward,
low-risk behavior and no live incident has ever implicated it).
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from unittest import mock

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import download_earnings_calendar_forward as dcf  # noqa: E402


def _response(status_code: int, payload: dict | None = None) -> mock.Mock:
    resp = mock.Mock()
    resp.status_code = status_code
    resp.json.return_value = payload or {}
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.exceptions.HTTPError(response=resp)
    else:
        resp.raise_for_status.side_effect = None
    return resp


def test_fetch_succeeds_on_first_try_no_retry_needed(monkeypatch):
    ok = _response(200, {"earningsCalendar": [{"symbol": "XYZ"}]})
    monkeypatch.setattr(dcf.requests, "get", mock.Mock(return_value=ok))
    monkeypatch.setattr(dcf.time, "sleep", mock.Mock())

    result = dcf.fetch_forward_calendar(date(2026, 8, 31), date(2026, 9, 5), "key")

    assert result == [{"symbol": "XYZ"}]
    dcf.time.sleep.assert_not_called()


def test_fetch_retries_on_5xx_then_succeeds(monkeypatch):
    responses = [_response(503), _response(503), _response(200, {"earningsCalendar": [{"symbol": "OK"}]})]
    monkeypatch.setattr(dcf.requests, "get", mock.Mock(side_effect=responses))
    sleep_mock = mock.Mock()
    monkeypatch.setattr(dcf.time, "sleep", sleep_mock)

    result = dcf.fetch_forward_calendar(date(2026, 8, 31), date(2026, 9, 5), "key", retries=3, backoff_seconds=1.0)

    assert result == [{"symbol": "OK"}]
    assert sleep_mock.call_count == 2  # slept between attempts 1->2 and 2->3, not after the final success


def test_fetch_raises_after_exhausting_retries_on_persistent_5xx(monkeypatch):
    monkeypatch.setattr(dcf.requests, "get", mock.Mock(return_value=_response(503)))
    monkeypatch.setattr(dcf.time, "sleep", mock.Mock())

    with pytest.raises(requests.exceptions.HTTPError):
        dcf.fetch_forward_calendar(date(2026, 8, 31), date(2026, 9, 5), "key", retries=3, backoff_seconds=1.0)

    assert dcf.requests.get.call_count == 3


def test_fetch_does_not_retry_a_4xx(monkeypatch):
    """A bad API key or bad params will never succeed on retry -- see the function's own docstring."""
    get_mock = mock.Mock(return_value=_response(401))
    monkeypatch.setattr(dcf.requests, "get", get_mock)
    monkeypatch.setattr(dcf.time, "sleep", mock.Mock())

    with pytest.raises(requests.exceptions.HTTPError):
        dcf.fetch_forward_calendar(date(2026, 8, 31), date(2026, 9, 5), "key", retries=3, backoff_seconds=1.0)

    assert get_mock.call_count == 1  # no retries burned on a non-retry-eligible error


def test_fetch_retries_on_connection_error_not_just_http_error(monkeypatch):
    monkeypatch.setattr(
        dcf.requests, "get",
        mock.Mock(side_effect=[requests.exceptions.ConnectionError("refused"), _response(200, {"earningsCalendar": []})]),
    )
    monkeypatch.setattr(dcf.time, "sleep", mock.Mock())

    result = dcf.fetch_forward_calendar(date(2026, 8, 31), date(2026, 9, 5), "key", retries=2, backoff_seconds=1.0)

    assert result == []


def test_main_degrades_gracefully_and_leaves_existing_output_untouched(monkeypatch, tmp_path):
    """The live incident this fix responds to: main() must NOT crash with an
    unhandled traceback when the upstream fetch is persistently down -- it
    should print a concise warning, leave any existing calendar file exactly
    as it was, and exit 0 (a stale-but-present calendar is a normal,
    recoverable condition, not a hard failure)."""
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")
    out_path = tmp_path / "earnings_calendar_live.csv"
    out_path.write_text("date,ticker\n2026-08-30,AAPL\n")
    original_content = out_path.read_text()

    monkeypatch.setattr(dcf, "fetch_forward_calendar", mock.Mock(side_effect=requests.exceptions.HTTPError("still down")))

    exit_code = dcf.main(["--output", str(out_path)])

    assert exit_code == 0
    assert out_path.read_text() == original_content  # completely untouched, not truncated/overwritten


def test_main_returns_error_when_no_prior_calendar_exists_at_all(monkeypatch, tmp_path):
    """Graceful degradation only makes sense when there's something to degrade
    TO -- a persistent failure on a machine that has never successfully
    fetched anything is a real problem and should still surface as one."""
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")
    out_path = tmp_path / "does_not_exist.csv"

    monkeypatch.setattr(dcf, "fetch_forward_calendar", mock.Mock(side_effect=requests.exceptions.HTTPError("down")))

    exit_code = dcf.main(["--output", str(out_path)])

    assert exit_code == 1
