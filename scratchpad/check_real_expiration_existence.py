import json, time, urllib.request

manifest = json.load(open('scratchpad/trade_manifest_732_postfix.json'))
real_window = [m for m in manifest if m['earnings_date'] and m['earnings_date'] >= '2026-03-20']
print(f"Testing all {len(real_window)} in-window trades for real listed-expiration existence...")

results = []
for i, m in enumerate(real_window, 1):
    ticker, date, exp = m['ticker'], m['earnings_date'], m['expiration']
    url = f"https://api.onclickmedia.com/options/?ticker={ticker}&date={date}&expiration={exp}&data=all&output=json-v1"
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read())
    except Exception as e:
        results.append({"ticker": ticker, "date": date, "expiration": exp, "status": f"http_error:{e}"})
        time.sleep(3)
        continue
    if isinstance(data, dict) and "error" in data:
        results.append({"ticker": ticker, "date": date, "expiration": exp, "status": data["error"]})
    elif isinstance(data, list):
        rows = [r for r in data if "strike" in r]
        if rows:
            results.append({"ticker": ticker, "date": date, "expiration": exp, "status": "OK", "n_strikes": len(rows)})
        else:
            results.append({"ticker": ticker, "date": date, "expiration": exp, "status": data[0].get("warning", "empty") if data else "empty"})
    time.sleep(3)
    if i % 25 == 0:
        print(f"  [{i}/{len(real_window)}]")

with open('scratchpad/real_expiration_check.json', 'w') as f:
    json.dump(results, f, indent=2)

statuses = {}
for r in results:
    key = r['status'] if r['status'] == 'OK' or 'not found' in str(r['status']) else 'other'
    statuses[key] = statuses.get(key, 0) + 1
print("\n=== SUMMARY ===")
for k, v in statuses.items():
    print(f"{k}: {v} ({v/len(results)*100:.1f}%)")
