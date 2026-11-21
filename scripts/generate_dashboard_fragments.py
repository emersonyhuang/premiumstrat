#!/usr/bin/env python
"""Generates ready-to-paste HTML fragments for the dashboard's Research & Optimization section from the analytics JSON outputs."""
import json

import numpy as np

perf = json.load(open("output/analytics/performance.json"))
funnel = json.load(open("output/analytics/funnel.json"))
fi = json.load(open("output/analytics/feature_importance.json"))
cs = json.load(open("output/analytics/composite_score.json"))
bd = json.load(open("output/analytics/breakdowns.json"))

# -- equity curve SVG ------------------------------------------------------------
equity = perf["series"]["equity"]
n = len(equity)
step = max(1, n // 300)
pts = equity[::step]
if pts[-1] != equity[-1]:
    pts.append(equity[-1])
lo, hi = min(pts), max(pts)
w, h = 640, 140
xs = np.linspace(0, w, len(pts))
ys = [h - (v - lo) / (hi - lo) * h * 0.92 - 4 for v in pts]
path = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
area = path + f" L {w},{h} L 0,{h} Z"
print("=== EQUITY CURVE SVG ===")
print(f'<svg viewBox="0 0 {w} {h}" class="equity-svg" preserveAspectRatio="none">')
print(f'  <path d="{area}" class="equity-area"/>')
print(f'  <path d="{path}" class="equity-line" fill="none"/>')
print("</svg>")
print(f"start=${equity[0]:,.0f} end=${equity[-1]:,.0f}")

# -- drawdown SVG -----------------------------------------------------------------
dd = perf["series"]["drawdown_pct"]
pts_dd = dd[::step]
if pts_dd[-1] != dd[-1]:
    pts_dd.append(dd[-1])
lo_dd, hi_dd = min(pts_dd), 0
ys_dd = [4 + (v - hi_dd) / (lo_dd - hi_dd if lo_dd != hi_dd else 1) * (h - 8) for v in pts_dd]
xs_dd = np.linspace(0, w, len(pts_dd))
path_dd = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs_dd, ys_dd))
area_dd = path_dd + f" L {w},0 L 0,0 Z"
print("\n=== DRAWDOWN SVG ===")
print(f'<svg viewBox="0 0 {w} {h}" class="dd-svg" preserveAspectRatio="none">')
print(f'  <path d="{area_dd}" class="dd-area"/>')
print(f'  <path d="{path_dd}" class="dd-line" fill="none"/>')
print("</svg>")
print(f"max drawdown: {min(dd):.2f}%")

# -- funnel rows --------------------------------------------------------------------
print("\n=== FUNNEL ROWS ===")
for row in funnel["funnel"]:
    pct_of_total = row["remaining"] / funnel["funnel"][0]["entering"] * 100
    print(f'<div class="funnel-row"><span class="fl">{row["stage"]}</span><div class="funnel-track"><div class="funnel-fill" style="width:{pct_of_total:.1f}%"></div></div><span class="fv mono">{row["remaining"]}</span></div>')

# -- feature importance (logistic, ranked) ------------------------------------------
print("\n=== FEATURE IMPORTANCE ROWS (logistic |coef|) ===")
coefs = fi["logistic"]["coefficients"]
ranked = sorted(coefs.items(), key=lambda kv: -abs(kv[1]))
ranked = [(k, v) for k, v in ranked if not k.endswith("_missing")][:8]
maxabs = max(abs(v) for _, v in ranked)
for name, val in ranked:
    pct = abs(val) / maxabs * 100
    cls = "gain" if val > 0 else "loss"
    print(f'<div class="sweep-row"><span class="sl">{name}</span><div class="sweep-track"><div class="sweep-fill {cls}" style="left:0;width:{pct:.1f}%"></div></div><span class="sv">{val:+.3f}</span></div>')

# -- cold-start iv30/rv30 buckets -----------------------------------------------------
print("\n=== COLD-START IV30/RV30 BUCKET ROWS ===")
iv_buckets = [r for r in bd["iv30_rv30_bucket"] if r["group"] != "nan"]
order = ["<0.7", "0.7-1.0", "1.0-1.5", "1.5-2.5", ">2.5"]
iv_buckets = sorted(iv_buckets, key=lambda r: order.index(r["group"]) if r["group"] in order else 99)
maxpnl = max(abs(r["total_pnl"]) for r in iv_buckets)
for r in iv_buckets:
    pct = abs(r["total_pnl"]) / maxpnl * 100
    cls = "gain" if r["total_pnl"] >= 0 else "loss"
    left = 50 - pct / 2 if r["total_pnl"] < 0 else 50
    print(f'<div class="sweep-row"><span class="sl">{r["group"]}<span class="sub">{r["trades"]} trades, {r["win_rate"]*100:.0f}% win</span></span><div class="sweep-track"><div class="sweep-zero-line" style="left:50%"></div><div class="sweep-fill {cls}" style="left:{left:.1f}%;width:{pct/2:.1f}%"></div></div><span class="sv" style="color:var(--{cls})">${r["total_pnl"]:,.0f}</span></div>')

print(f"\ncold-start total: ${sum(r['total_pnl'] for r in iv_buckets):,.0f}")
print(f"cold-start excl 1.0-1.5: ${sum(r['total_pnl'] for r in iv_buckets if r['group']!='1.0-1.5'):,.0f}")
