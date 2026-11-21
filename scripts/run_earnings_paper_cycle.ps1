<#
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Polling wrapper for Task Scheduler: refreshes the forward earnings calendar
(scripts/download_earnings_calendar_forward.py), then invokes `paper earnings
run --run-time` TWICE against the SAME poll tick -- an early exits-only pass
(default 09:45 US Eastern, its own --last-run-marker) followed by the normal
full entry+exit cycle (16:15 US Eastern) -- each self-gates independently via
execution.scheduling.should_run_now against a real US-Eastern-aware clock and
its own persisted last-run-date marker, exiting immediately without touching
the gateway unless it's actually at/after ITS run-time on a trading day it
hasn't already run for today.

The early exits-only pass (added 2026-08-28) exists to close overnight 1-DTE
earnings positions shortly after the post-earnings reaction instead of only
ever checking at 16:15 -- a full trading session later, which a real 72,500-
event earnings-options backtest ("Volatility Vibes" YouTube channel) found to
be "a consistent loser" from post-earnings-announcement drift. It NEVER opens
new positions (`--exits-only`) -- only the 16:15 pass scans for new entries.
See cmd_paper_earnings_run's `--exits-only` handling in alpha_bot_engine.py
for the full rationale, including why this can't be backtest-validated (no
intraday historical data in this project).

Meant to be registered as a FREQUENT trigger (e.g. every 15 minutes, every
day) rather than a single fixed local-clock time. Live-verified 2026-07-29:
this host's local clock is Taipei time (UTC+8 vs US Eastern's UTC-4/-5), and
Taipei observes no DST while the US does -- a single fixed local-time trigger
meant to approximate "shortly after the US close" needs manual correction
twice a year across US DST transitions, and gets it wrong by a full offset
if the host's timezone is ever anything other than what was assumed when the
trigger was set. Polling frequently and letting the US-Eastern-aware
--run-time check inside the CLI itself decide "is it actually time" removes
that fragility entirely -- correct on every single invocation, regardless of
host timezone or DST state. The calendar refresh runs on every poll too
(cheap, and Finnhub's free tier is far more generous than a 15-minute cadence
needs -- see download_earnings_calendar_forward.py's module docstring) so
newly-confirmed bmo/amc entries show up as soon as Finnhub has them, not just
once a day.

If the calendar refresh step fails (e.g. Finnhub hiccup, network blip), this
deliberately does NOT abort -- it logs a warning and proceeds to `paper
earnings run` against whatever output/earnings_calendar_live.csv already
exists from the last successful refresh, rather than skipping this poll's
cycle over a transient fetch failure.

Prerequisite this script does NOT handle: config.BROKER's gateway (IB
Gateway/TWS paper port by default) must already be running and logged in
whenever a poll actually decides it's time to run -- an unattended paper-
trading setup still requires that gateway process to be up and authenticated
on its own, independent of this script or Task Scheduler.

Registering this as a scheduled task (run once, from an elevated or normal
PowerShell prompt) -- fires every 15 minutes, every day; --run-time inside
the CLI itself is what actually restricts real activity to trading days at
or after the real US close:

    schtasks /create /tn "AlphaBotEarningsPaperCycle" /sc minute /mo 15 /f `
        /tr "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"C:\Users\BC-Tech\alpha_bot_engine\scripts\run_earnings_paper_cycle.ps1`""

Logs to logs/earnings_paper_cycle.log (created if missing) in addition to
whatever alerts/notifier.py's email notifier is already configured for
inside cmd_paper_earnings_run itself. Most poll entries will just be a single
"Not yet time to run" line -- that's expected, not an error; it's the same
role a heartbeat line would play (evidence the poll loop is alive), not noise
to suppress.
#>
param(
    [string]$RepoDir = "C:\Users\BC-Tech\alpha_bot_engine",
    [double]$StartingNetLiq = 1000000.0,
    [string]$CalendarCsv = "output\earnings_calendar_live.csv",
    [string]$TickerQualityCsv = "output\earnings_ticker_quality_summary.csv",
    [string]$RunTime = "16:15",
    [string]$LastRunMarker = "control\earnings_last_run_date.txt",
    [string]$EarlyExitRunTime = "09:45",
    [string]$EarlyExitLastRunMarker = "control\earnings_early_exit_last_run_date.txt"
)

Set-Location $RepoDir

$logDir = Join-Path $RepoDir "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir "earnings_paper_cycle.log"

function Log($msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    Add-Content -Path $logFile -Value $line -Encoding utf8
    Write-Output $line
}

# Native commands' combined stdout/stderr are appended via cmd.exe's own
# redirection (not PowerShell's `*>>`/`2>&1`), which in Windows PowerShell 5.1
# wraps every stderr line in a NativeCommandError ErrorRecord and writes
# UTF-16 to the log file -- both cosmetic bugs, not real failures, but they
# make the log file unreadable. cmd.exe redirects raw bytes with neither problem.

Log "=== Poll tick ==="

Log "Refreshing forward earnings calendar..."
cmd /c "python scripts\download_earnings_calendar_forward.py >> `"$logFile`" 2>&1"
if ($LASTEXITCODE -ne 0) {
    Log "WARNING: forward calendar refresh failed (exit $LASTEXITCODE) -- proceeding with whatever $CalendarCsv already exists from a prior run."
}

Log "Checking early exits-only cycle (--run-time self-gates; most polls exit here without touching the gateway)..."
cmd /c "python alpha_bot_engine.py paper earnings run --exits-only --starting-net-liq $StartingNetLiq --calendar-csv $CalendarCsv --ticker-quality-csv $TickerQualityCsv --run-time $EarlyExitRunTime --last-run-marker $EarlyExitLastRunMarker >> `"$logFile`" 2>&1"
$earlyExitCode = $LASTEXITCODE
if ($earlyExitCode -ne 0) {
    Log "ERROR: early exits-only cycle exited with code $earlyExitCode"
} else {
    Log "early exits-only cycle tick completed OK"
}

Log "Checking earnings cycle (--run-time self-gates; most polls exit here without touching the gateway)..."
cmd /c "python alpha_bot_engine.py paper earnings run --starting-net-liq $StartingNetLiq --calendar-csv $CalendarCsv --ticker-quality-csv $TickerQualityCsv --run-time $RunTime --last-run-marker $LastRunMarker >> `"$logFile`" 2>&1"
$exitCode = $LASTEXITCODE
if ($exitCode -ne 0) {
    Log "ERROR: paper earnings run exited with code $exitCode"
} else {
    Log "paper earnings run tick completed OK"
}

Log "=== Done ==="
if ($earlyExitCode -ne 0) { exit $earlyExitCode }
exit $exitCode
