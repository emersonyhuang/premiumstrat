import json, time, urllib.request

sample = [
 ("AMT","2026-02-23","2026-02-24",196.18,184.48,2085.0,2085.0),
 ("EPAC","2026-03-25","2026-03-26",41.9,34.76,224.0,260.0),
 ("SCCO","2026-07-20","2026-07-21",180.03,170.56,-2150.0,1685.0),
 ("HUT","2026-02-24","2026-02-25",63.34,56.08,204.0,260.0),
 ("RAPP","2026-03-09","2026-03-10",34.65,28.01,241.0,241.0),
]

results = []
for ticker, date, exp, call_strike, put_strike, realized_pnl, credit_received in sample:
    url = f"https://api.onclickmedia.com/options/?ticker={ticker}&date={date}&expiration={exp}&data=all&output=json-v1"
    row = {"ticker": ticker, "date": date, "expiration": exp,
           "backtest_credit_received": credit_received, "backtest_realized_pnl": realized_pnl}
    try:
        with urllib.request.urlopen(url, timeout=20) as resp:
            data = json.loads(resp.read())
    except Exception as e:
        row["error"] = str(e)
        results.append(row)
        print(row)
        time.sleep(8)
        continue
    if isinstance(data, dict) and "error" in data:
        row["error"] = data["error"]
    elif isinstance(data, list):
        rows = [r for r in data if "strike" in r]
        if not rows or (len(rows) == 1 and "warning" in data[0]):
            row["warning"] = data[0].get("warning") if data and "warning" in data[0] else "no rows"
        else:
            calls = [r for r in rows if r.get("type") == "call"]
            puts = [r for r in rows if r.get("type") == "put"]
            nearest_call = min(calls, key=lambda r: abs(r["strike"] - call_strike)) if calls else None
            nearest_put = min(puts, key=lambda r: abs(r["strike"] - put_strike)) if puts else None
            row["n_strikes_total"] = len(rows)
            row["call_strike_target"] = call_strike
            row["call_strike_found"] = nearest_call["strike"] if nearest_call else None
            row["call_exact"] = nearest_call is not None and abs(nearest_call["strike"] - call_strike) < 0.5
            row["put_strike_target"] = put_strike
            row["put_strike_found"] = nearest_put["strike"] if nearest_put else None
            row["put_exact"] = nearest_put is not None and abs(nearest_put["strike"] - put_strike) < 0.5
            if nearest_call:
                row["call_bid"] = nearest_call.get("bid"); row["call_ask"] = nearest_call.get("ask")
                row["call_bid_size"] = nearest_call.get("bid_size"); row["call_ask_size"] = nearest_call.get("ask_size")
                row["call_oi"] = nearest_call.get("open_interest"); row["call_vol"] = nearest_call.get("volume")
            if nearest_put:
                row["put_bid"] = nearest_put.get("bid"); row["put_ask"] = nearest_put.get("ask")
                row["put_bid_size"] = nearest_put.get("bid_size"); row["put_ask_size"] = nearest_put.get("ask_size")
                row["put_oi"] = nearest_put.get("open_interest"); row["put_vol"] = nearest_put.get("volume")
            if nearest_call and nearest_put:
                real_straddle_mid = (nearest_call["bid"]+nearest_call["ask"])/2 + (nearest_put["bid"]+nearest_put["ask"])/2
                row["real_straddle_mid_x100"] = round(real_straddle_mid * 100, 2)
    results.append(row)
    print(json.dumps(row, indent=2, default=str))
    time.sleep(8)

with open("scratchpad/onclickmedia_verify_small.json", "w") as f:
    json.dump(results, f, indent=2)
