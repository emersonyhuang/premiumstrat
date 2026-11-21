import json, time, urllib.request, urllib.parse

sample = [
 ("BWB","2026-01-27","2026-01-28",19.93,17.36),
 ("AREC","2025-10-24","2025-10-27",4.5,3.52),
 ("CXT","2026-02-11","2026-02-12",54.46,49.68),
 ("DT","2026-05-12","2026-05-13",42.41,36.81),
 ("SNX","2025-09-24","2025-09-25",159.13,143.74),
 ("BLK","2025-10-13","2025-10-14",1185.21,1127.77),
 ("MLYS","2026-03-12","2026-03-13",28.05,26.03),
 ("MS","2025-10-14","2025-10-15",160.05,151.06),
 ("XEL","2026-02-04","2026-02-05",77.81,74.74),
 ("ABT","2026-04-15","2026-04-16",103.86,99.47),
 ("APLD","2025-10-08","2025-10-09",32.68,25.23),
 ("NPWR","2026-03-09","2026-03-10",2.04,1.86),
 ("RCAT","2025-11-13","2025-11-14",8.79,7.09),
 ("MU","2025-09-22","2025-09-23",176.36,155.82),
 ("PNC","2025-10-14","2025-10-15",194.36,185.52),
]

results = []
for ticker, date, exp, call_strike, put_strike in sample:
    row = {"ticker": ticker, "date": date, "expiration": exp}
    for label, opt_type in [("call", "call"), ("put", "put")]:
        url = f"https://api.onclickmedia.com/options/?ticker={ticker}&date={date}&expiration={exp}&type={opt_type}&data=all&output=json-v1"
        try:
            with urllib.request.urlopen(url, timeout=20) as resp:
                data = json.loads(resp.read())
        except Exception as e:
            row[f"{label}_error"] = str(e)
            continue
        if isinstance(data, dict) and "error" in data:
            row[f"{label}_error"] = data["error"]
        elif isinstance(data, list):
            rows = [r for r in data if "strike" in r]
            row[f"{label}_n_strikes"] = len(rows)
            target = call_strike if label == "call" else put_strike
            nearest = min(rows, key=lambda r: abs(r["strike"] - target)) if rows else None
            row[f"{label}_nearest_strike"] = nearest["strike"] if nearest else None
            row[f"{label}_target_strike"] = target
            row[f"{label}_exact_match"] = nearest is not None and abs(nearest["strike"] - target) < 0.5
            if nearest:
                row[f"{label}_bid"] = nearest.get("bid")
                row[f"{label}_ask"] = nearest.get("ask")
                row[f"{label}_oi"] = nearest.get("open_interest")
                row[f"{label}_vol"] = nearest.get("volume")
        time.sleep(0.4)
    results.append(row)
    print(row)

with open("scratchpad/onclickmedia_coverage_test.json", "w") as f:
    json.dump(results, f, indent=2)
