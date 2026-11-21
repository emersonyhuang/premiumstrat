# alpha_bot_engine

Educational/operational tool only. Not financial advice. Past strategy
descriptions are not guarantees of future performance.

VRP (volatility risk premium) harvesting strategy — weekly delta-target short
strangles/iron condors on a diversified ETF basket — with a backtester and a
paper-trading runner. **There is no live-trading code path anywhere in this
project.** `config.MODE` only ever takes `"backtest"` or `"paper"`; there is
no `--live` flag, and every broker connection is hardcoded to a paper/simulated
environment (enforced twice, independently — see `gateway/moomoo_client.py`
and `gateway/ibkr_client.py`'s module docstrings).

## Setup

```
pip install -r requirements.txt
cp .env.example .env   # fill in credentials -- .env is gitignored, never commit it
```

`config.BROKER` picks which paper-trading gateway is used: `"ibkr"` (default)
or `"moomoo"`.

### IBKR (default)

1. Install and run **IB Gateway** (recommended over TWS for unattended use —
   it's the lighter-weight, automation-oriented app IBKR itself recommends for
   scripted access) or TWS.
2. Log in to your **paper trading** account (paper account IDs are always
   `DU`-prefixed — this project verifies that prefix before placing any order,
   in addition to only ever connecting on a paper port).
3. Enable API access: Configuration → API → Settings → "Enable ActiveX and
   Socket Clients" checked.
4. Confirm the port matches `.env`'s `IBKR_PORT`:
   - IB Gateway, paper: **4002** (default)
   - TWS, paper: **7497**
   - *(4001/7496 are the live-account ports — this project refuses to start if
     `IBKR_PORT` is set to either; see `config.py`'s import-time assertion.)*
5. Add `127.0.0.1` to the API's Trusted IPs.

**Known operational limitation**: unlike Moomoo's OpenD, an IB Gateway/TWS
paper session still expires roughly every 24h and needs a 2FA re-login on your
phone — this is IBKR's own auth model, not something this codebase controls.
For fully unattended operation, look at **IBC** (a widely-used third-party
auto-restart/relogin tool for IB Gateway). Absent that, plan on logging back in
once a day if you're leaving this running for more than a day unattended.

### Moomoo (`BROKER=moomoo`)

Install and run **OpenD**, log in, and set `MOOMOO_UNLOCK_PWD_MD5` (the MD5
hash of your trade-unlock password, never the plaintext) in `.env`. See
`gateway/moomoo_client.py`'s module docstring.

### Historical data (needed either way)

```
python scripts/download_ibkr_data.py           # full history -> output/
python alpha_bot_engine.py download-data        # output/ -> backtest/_cache/
```

## Running

```
# One backtest
python alpha_bot_engine.py backtest etf --start 2023-01-01 --end 2023-12-29

# One paper-trading cycle, then exit
python alpha_bot_engine.py paper etf run

# Run continuously (see "Running continuously" below)
python alpha_bot_engine.py paper daemon
```

Full command list: `python alpha_bot_engine.py --help`.

## Running continuously

The strategy is a **daily bar** strategy throughout (every measurement is
keyed by a date, not an intraday timestamp), so "continuous" here means: stay
running and do one consolidated cycle (check stop-losses/profit-targets →
handle any Friday expirations/rolls → scan for new entries) once per trading
day, for as long as the process is alive.

**`paper daemon` must be a single, long-running process — not something a
scheduler restarts fresh every day.** The one-shot commands (`paper etf run`,
`paper roll-friday`) each start a brand-new process with no memory of
yesterday's open positions in memory; they safely reconstruct what's open from
the trade journal on every call (see `execution/state_recovery.py`), but that
reconstruction is a best-effort fallback for a restart, not the normal path.
The daemon simply never has to fall back to it during ordinary operation,
which is both simpler and safer.

```
python alpha_bot_engine.py paper daemon --run-time 16:15
```

This runs forever, waking every `--poll-interval-seconds` (default 60) to
check whether it's past `--run-time` (default 16:15 local, after the 16:00 ET
close) on a trading day it hasn't already run today. **All you have to do is
leave the machine it's running on powered on** — there's no background-service
wrapper here, so if you close the terminal (or the process otherwise exits),
it stops running until you start it again (whereupon it recovers state from
the journal automatically).

To actually run 24/7 including while your own computer is off, point this at
an always-on host instead — a small cloud VM (a few dollars/month is plenty:
this process is nearly idle almost all day) works identically, since nothing
here is Windows-specific. That's a deployment change, not a code change.

### Keeping price/IV history current

The VRP screen needs a multi-year price/IV lookback that a live feed can't
provide, so it's cache-file based (`backtest/_cache/`) and doesn't update
itself. Refresh it on its own daily schedule, separate from the trading
daemon:

```
python scripts/download_ibkr_data.py --incremental
python alpha_bot_engine.py download-data
```

(`--incremental` only fetches bars newer than what's already on disk, not the
full history every time.)

### Watching for trouble

- **Per-trade emails**: every entry/exit sends an email (if `ALERT_SMTP_HOST`/
  `ALERT_EMAIL_TO` are set in `.env` — otherwise alerting is silently a no-op,
  everything still goes to the trade journal). A failed cycle also emails, via
  the daemon's own top-level exception handler.
- **The daemon dying entirely** (not just a failed cycle) can't alert from
  inside a process that no longer exists. It writes a heartbeat file
  (`control/heartbeat.txt` by default) on every poll tick; schedule
  `scripts/check_heartbeat.py` separately (e.g. every 15–20 minutes via
  Windows Task Scheduler or cron) to email if that file goes stale:
  ```
  python scripts/check_heartbeat.py --max-age-minutes 20
  ```
- **Kill switch**: create `control/STOP` (any content) to stop new entries
  immediately; remove it to resume. Checked before every order.

### Suggested schedule (Windows Task Scheduler, or cron on Linux)

| Task | When | Command |
|---|---|---|
| Trading daemon | At startup / log-on, kept running | `python alpha_bot_engine.py paper daemon` |
| Data refresh | Once daily, before the daemon's run-time | `python scripts/download_ibkr_data.py --incremental && python alpha_bot_engine.py download-data` |
| Heartbeat check | Every 15–20 min | `python scripts/check_heartbeat.py` |

## Tests

```
python -m pytest
```
