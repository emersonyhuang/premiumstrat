#!/usr/bin/env python
"""Generates the full 'Performance Deep Dive' (Phase 1) HTML section for the dashboard
from output/analytics/{performance,distributions,monthly,drawdowns,exit_mechanics}.json.
Prints one big HTML block to stdout -- redirect to a file and splice into the dashboard."""
import json

import numpy as np

perf = json.load(open("output/analytics/performance.json"))
dist = json.load(open("output/analytics/distributions.json"))
monthly = json.load(open("output/analytics/monthly.json"))
dd = json.load(open("output/analytics/drawdowns.json"))
exitm = json.load(open("output/analytics/exit_mechanics.json"))

W, H = 640, 120


def line_svg(values, css_class_area, css_class_line, clamp=None):
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return "<svg></svg>"
    lo, hi = min(vals), max(vals)
    if clamp:
        lo, hi = clamp
    span = (hi - lo) or 1.0
    n = len(values)
    xs = np.linspace(0, W, n)
    pts = []
    for x, v in zip(xs, values):
        if v is None:
            continue
        y = H - (v - lo) / span * (H - 8) - 4
        pts.append((x, y))
    path = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = path + f" L {pts[-1][0]:.1f},{H} L {pts[0][0]:.1f},{H} Z"
    return (f'<svg viewBox="0 0 {W} {H}" preserveAspectRatio="none">'
            f'<path d="{area}" class="{css_class_area}"/>'
            f'<path d="{path}" class="{css_class_line}" fill="none"/></svg>')


def hist_svg(hist, color_var="--accent", w=560, h=110):
    counts = hist.get("counts", [])
    if not counts:
        return "<svg></svg>"
    maxc = max(counts) or 1
    n = len(counts)
    bw = w / n
    bars = []
    for i, c in enumerate(counts):
        bh = c / maxc * (h - 6)
        x = i * bw
        y = h - bh
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(bw-1,0.5):.1f}" height="{bh:.1f}" fill="var({color_var})" opacity="0.85"/>')
    zero_x = None
    edges = hist.get("bin_edges", [])
    if edges and edges[0] < 0 < edges[-1]:
        zero_frac = (0 - edges[0]) / (edges[-1] - edges[0])
        zero_x = zero_frac * w
    zero_line = f'<line x1="{zero_x:.1f}" y1="0" x2="{zero_x:.1f}" y2="{h}" stroke="var(--text-dim)" stroke-dasharray="3,3" opacity="0.5"/>' if zero_x is not None else ""
    return f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none">{"".join(bars)}{zero_line}</svg>'


print("=== ROLLING METRICS CHARTS ===")
for key, cls_a, cls_l, label in [
    ("rolling30_sharpe", "equity-area", "equity-line", "Rolling 30-trade Sharpe"),
    ("rolling30_sortino", "equity-area", "equity-line", "Rolling 30-trade Sortino"),
    ("rolling30_profit_factor", "equity-area", "equity-line", "Rolling 30-trade profit factor"),
    ("rolling30_winrate", "equity-area", "equity-line", "Rolling 30-trade win rate"),
    ("rolling30_expectancy", "equity-area", "equity-line", "Rolling 30-trade expectancy ($/trade)"),
    ("rolling30_max_drawdown_pct", "dd-area", "dd-line", "Rolling 30-trade max drawdown (%)"),
]:
    vals = perf["series"][key]
    print(f"--- {label} ---")
    print(line_svg(vals, cls_a, cls_l))

print("\n=== HISTOGRAMS ===")
for key, label in [
    ("pnl", "Trade P&L"),
    ("return_on_bpr", "Return on BPR"),
    ("holding_period_days", "Holding period (days)"),
    ("credit_received", "Credit received"),
    ("bpr_position_size", "Position size (BPR)"),
]:
    print(f"--- {label} ---")
    print(hist_svg(dist[key]))

print("--- Realized/implied move ratio ---")
print(hist_svg(exitm["realized_over_implied_move"]))
print("--- IV crush ratio ---")
print(hist_svg(exitm["iv_crush_ratio"]))

print("\n=== MONTHLY HEATMAP ROWS ===")
years = monthly["heatmap_years"]
grid = monthly["heatmap_grid_pct_of_starting_nav"]
vals_flat = [v for row in grid for v in row if v is not None]
max_abs = max(abs(v) for v in vals_flat) if vals_flat else 1.0
for y, row in zip(years, grid):
    cells = []
    for v in row:
        if v is None:
            cells.append('<div class="heat-cell heat-empty"></div>')
        else:
            intensity = min(abs(v) / max_abs, 1.0)
            color = "gain" if v >= 0 else "loss"
            cells.append(f'<div class="heat-cell heat-{color}" style="opacity:{0.15+0.85*intensity:.2f}" title="{v:+.2f}%">{v:+.1f}</div>')
    print(f'<div class="heat-row"><span class="heat-year">{y}</span>{"".join(cells)}</div>')

print("\n=== DRAWDOWN TABLE ROWS (top 10 by depth) ===")
for e in dd["episodes"][:10]:
    status = "open" if not e["recovered"] else ""
    print(f'<tr><td>{e["start_date"]}</td><td>{e["end_date"]}</td>'
          f'<td class="num" style="color:var(--loss)">{e["depth_pct_of_nav"]:+.3f}%</td>'
          f'<td class="num">${e["depth_dollars"]:,.0f}</td>'
          f'<td class="num">{e["duration_trades"]}</td>'
          f'<td class="num">{e["duration_calendar_days"]}d</td>'
          f'<td>{e["dominant_loss_reason"]} &times;{e["dominant_loss_reason_count"]}</td></tr>')

print("\n=== BEST/WORST MONTHS ===")
for label, rows in [("Best", monthly["best_months"]), ("Worst", monthly["worst_months"])]:
    print(f"--- {label} ---")
    for r in rows:
        print(f'<div class="bar-row"><span class="bar-label">{r["month"]}</span>'
              f'<span class="bar-val" style="color:var(--{"gain" if r["total_pnl"]>=0 else "loss"})">${r["total_pnl"]:,.0f} ({r["trades"]}t)</span></div>')

print("\n=== EXIT REASON TABLE ===")
for reason, s in sorted(exitm["exit_reason_breakdown"].items(), key=lambda kv: -kv[1]["total_pnl"]):
    pf = s["profit_factor"]
    pf_str = f"{pf:.2f}" if pf is not None and np.isfinite(pf) else str(pf)
    print(f'<tr><td>{reason}</td><td class="num">{s["count"]}</td><td class="num">{s["pct_of_trades"]*100:.1f}%</td>'
          f'<td class="num" style="color:var(--{"gain" if s["total_pnl"]>=0 else "loss"})">${s["total_pnl"]:,.0f}</td>'
          f'<td class="num">{s["win_rate"]*100:.1f}%</td><td class="num">{pf_str}</td>'
          f'<td class="num">${s["expectancy"]:,.2f}</td></tr>')

print("\n=== YEAR OVER YEAR TABLE ===")
for y, s in sorted(monthly["year_over_year"].items()):
    print(f'<tr><td>{y}</td><td class="num">{s["trades"]}</td>'
          f'<td class="num" style="color:var(--gain)">${s["total_pnl"]:,.0f}</td>'
          f'<td class="num">{s["pct_of_starting_nav"]:+.2f}%</td>'
          f'<td class="num">{s["win_rate"]*100:.1f}%</td>'
          f'<td class="num">{s["profit_factor"]:.2f}</td></tr>')
