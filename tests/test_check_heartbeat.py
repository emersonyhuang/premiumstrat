"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
from datetime import datetime, timedelta

from scripts.check_heartbeat import check


def test_check_unhealthy_when_file_missing(tmp_path):
    healthy, message = check(tmp_path / "heartbeat.txt", max_age_minutes=20)
    assert healthy is False
    assert "does not exist" in message


def test_check_healthy_when_recently_updated(tmp_path):
    path = tmp_path / "heartbeat.txt"
    path.write_text(datetime.now().isoformat())
    healthy, message = check(path, max_age_minutes=20)
    assert healthy is True
    assert "OK" in message


def test_check_unhealthy_when_stale(tmp_path):
    path = tmp_path / "heartbeat.txt"
    path.write_text((datetime.now() - timedelta(minutes=45)).isoformat())
    healthy, message = check(path, max_age_minutes=20)
    assert healthy is False
    assert "threshold: 20 minutes" in message


def test_check_unhealthy_on_unparseable_content(tmp_path):
    path = tmp_path / "heartbeat.txt"
    path.write_text("not-a-timestamp")
    healthy, message = check(path, max_age_minutes=20)
    assert healthy is False
    assert "unparseable" in message
