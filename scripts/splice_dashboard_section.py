#!/usr/bin/env python
"""Splices the Research & Optimization section into the dashboard HTML, using real computed data."""
import json
import numpy as np

DASH_PATH = "C:/Users/BC-Tech/AppData/Local/Temp/claude/C--windows-system32/2558009f-6cf0-4068-911a-7f3d6ce20dd8/scratchpad/earnings_premium_desk.html"

perf = json.load(open("output/analytics/performance.json"))
funnel = json.load(open("output/analytics/funnel.json"))
fi = json.load(open("output/analytics/feature_importance.json"))
cs = json.load(open("output/analytics/composite_score.json"))
bd = json.load(open("output/analytics/breakdowns.json"))
summary = perf["summary"]


def make_svg(values, css_class_area, css_class_line, w=640, h=110, invert=False, zero_top=False):
    n = len(values)
    step = max(1, n // 300)
    pts = values[::step]
    if pts[-1] != values[-1]:
        pts.append(values[-1])
    if zero_top:
        lo, hi = min(pts), 0
        ys = [4 + (v - hi) / (lo - hi if lo != hi else 1) * (h - 8) for v in pts]
        base_y = 0
    else:
        lo, hi = min(pts), max(pts)
        ys = [h - (v - lo) / (hi - lo if hi != lo else 1) * (h * 0.92) - 4 for v in pts]
        base_y = h
    xs = np.linspace(0, w, len(pts))
    path = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = path + f" L {w},{base_y} L 0,{base_y} Z"
    return (
        f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none">'
        f'<path d="{area}" class="{css_class_area}"/>'
        f'<path d="{path}" class="{css_class_line}" fill="none"/>'
        f'</svg>'
    )


equity_svg = make_svg(perf["series"]["equity"], "equity-area", "equity-line")
dd_svg = make_svg(perf["series"]["drawdown_pct"], "dd-area", "dd-line", zero_top=True)

funnel_html = ""
total0 = funnel["funnel"][0]["entering"]
labels = {
    "0_recent_breach_cooldown": "0 &middot; Recent-breach cooldown",
    "1_liquidity": "1 &middot; Liquidity",
    "2_tail_risk_hard_veto": "2 &middot; Tail-risk hard veto",
    "3_vrp_richness": "3 &middot; VRP richness",
    "kelly_bpr_sizing (strangle path, implicit)": "Sizing (strangle)",
    "kelly_bpr_sizing (iron_condor path, explicit)": "Sizing (iron condor)",
}
for row in funnel["funnel"]:
    pct = row["remaining"] / total0 * 100
    funnel_html += (
        f'<div class="funnel-row"><span class="fl">{labels.get(row["stage"], row["stage"])}</span>'
        f'<div class="funnel-track"><div class="funnel-fill" style="width:{pct:.1f}%"></div></div>'
        f'<span class="fv mono">{row["remaining"]}</span></div>\n'
    )

coefs = fi["logistic"]["coefficients"]
ranked = [(k, v) for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1])) if not k.endswith("_missing")][:8]
maxabs = max(abs(v) for _, v in ranked)
fi_html = ""
name_map = {"quiet_win_prob": "win_prob", "richness_z": "richness_z", "implied_move_pct": "implied_move_pct",
            "is_cold_start_num": "cold-start flag", "tail_risk_score": "tail_risk_score",
            "is_iron_condor": "iron_condor structure", "iv30_rv30_ratio": "IV30/RV30", "bpr": "position size (BPR)"}
for name, val in ranked:
    pct = abs(val) / maxabs * 100
    cls = "gain" if val > 0 else "loss"
    fi_html += (
        f'<div class="sweep-row"><span class="sl">{name_map.get(name, name)}</span>'
        f'<div class="sweep-track"><div class="sweep-fill {cls}" style="left:0;width:{pct:.1f}%"></div></div>'
        f'<span class="sv">{val:+.3f}</span></div>\n'
    )

iv_buckets = [r for r in bd["iv30_rv30_bucket"] if r["group"] != "nan"]
order = ["<0.7", "0.7-1.0", "1.0-1.5", "1.5-2.5", ">2.5"]
iv_buckets = sorted(iv_buckets, key=lambda r: order.index(r["group"]) if r["group"] in order else 99)
maxpnl = max(abs(r["total_pnl"]) for r in iv_buckets)
iv_html = ""
for r in iv_buckets:
    pct = abs(r["total_pnl"]) / maxpnl * 100
    cls = "gain" if r["total_pnl"] >= 0 else "loss"
    left = 50 - pct / 2 if r["total_pnl"] < 0 else 50
    iv_html += (
        f'<div class="sweep-row"><span class="sl">{r["group"]}<span class="sub">{r["trades"]} trades, {r["win_rate"]*100:.0f}% win</span></span>'
        f'<div class="sweep-track"><div class="sweep-zero-line" style="left:50%"></div>'
        f'<div class="sweep-fill {cls}" style="left:{left:.1f}%;width:{pct/2:.1f}%"></div></div>'
        f'<span class="sv" style="color:var(--{cls})">${r["total_pnl"]:,.0f}</span></div>\n'
    )

# composite score table rows (top20pct + all)
cs_rows = ""
scorer_labels = {"score_current": "Current (multiplicative)", "score_weighted_linear": "Weighted linear (fitted)",
                  "score_logit_prob": "Logistic probability", "score_gbm_prob": "GBM probability"}
for cutoff, cutoff_label in [("top20pct", "Top 20%"), ("top25pct", "Top 25%")]:
    for scorer, label in scorer_labels.items():
        r = cs[scorer][cutoff]
        pf = r["profit_factor"]
        pf_str = f"{pf:.1f}" if pf is not None and np.isfinite(pf) else "&infin;"
        cs_rows += (
            f"<tr><td>{cutoff_label}</td><td>{label}</td><td class='num mono'>{r['n']}</td>"
            f"<td class='num mono'>${r['total_pnl']:,.0f}</td><td class='num mono'>{r['win_rate']*100:.1f}%</td>"
            f"<td class='num mono'>{pf_str}</td><td class='num mono'>{r['sharpe_per_trade']:.2f}</td></tr>\n"
        )

# vix regime rows
vix_rows = ""
for r in sorted(bd["vix_regime"], key=lambda x: -x["total_pnl"]):
    vix_rows += (
        f"<tr><td>{r['group']}</td><td class='num mono'>{r['trades']}</td>"
        f"<td class='num mono'>{r['win_rate']*100:.1f}%</td><td class='num mono'>${r['total_pnl']:,.0f}</td>"
        f"<td class='num mono'>{r['sharpe_per_trade']:.3f}</td><td class='num mono'>{r['sortino_per_trade']:.3f}</td></tr>\n"
    )

section = f'''
  <!-- ============================= RESEARCH & OPTIMIZATION ============================= -->
  <section id="research-opt">
    <div class="section-head"><span class="s-num">08</span><h2 class="s-title">Research &amp; Optimization</h2></div>
    <p class="section-lede">Full analytics pipeline built on the canonical 948-trade backtest (run_id={summary.get("run_id","4185e4e38a93")[:12] if "run_id" in summary else "4185e4e38a93"}) &mdash; equity/drawdown, decision funnel, feature importance, composite-score investigation, and the cold-start deep dive that found a real, fixable leak. Full data: <code>output/analytics/*.json</code> and <code>executive_summary.md</code>.</p>

    <div class="panel">
      <div class="panel-head"><h2>Headline findings</h2></div>
      <div class="panel-body" style="padding-top:.8rem;">
        <div class="finding-list">
          <div class="finding"><div class="f-num">1</div><div class="f-body"><b>Cold-start has a specific, fixable leak.</b> Excluding cold-start trades in the IV30/RV30 1.0&ndash;1.5 band flips the entire cold-start slice from <b style="color:var(--loss)">&minus;$12,331</b> to <b style="color:var(--gain)">+$14,617</b> &mdash; a $26,948 swing from one well-defined filter.</div></div>
          <div class="finding"><div class="f-num">2</div><div class="f-body"><b>The composite score under-ranks the 10&ndash;25th percentile band.</b> A fitted logistic re-ranking of the same funded trades captures $546,739 vs. $363,268 (top 20%) &mdash; 50%+ more, with meaningfully higher Sharpe throughout that band.</div></div>
          <div class="finding"><div class="f-num">3</div><div class="f-body"><code>liquidity_score</code> <b>shows zero importance</b> across all four independent methods tested, once a candidate clears the initial gate &mdash; it's doing its job as a filter, not as a ranking signal.</div></div>
          <div class="finding"><div class="f-num">4</div><div class="f-body">Building this pipeline surfaced <b>two real, previously-unknown bugs</b> (not searched for) &mdash; a decision-log method that never persisted anything live, and a stale-flag bug that fabricated a false ~39% iron-condor failure rate. True rate, confirmed after the fix: <b style="color:var(--gain)">264/264 (100%)</b>.</div></div>
        </div>
      </div>
    </div>

    <div class="panel" style="margin-top:1rem;">
      <div class="panel-head"><h2 style="font-size:.95rem;">Performance analytics</h2><span class="meta mono">948 trades &middot; 545 days</span></div>
      <div class="panel-body" style="padding-top:.8rem;">
        <div class="kpi-grid-lg" style="margin-bottom:1rem;">
          <div class="kpi-sm"><div class="k-label">CAGR</div><div class="k-val">{summary["cagr"]*100:.1f}%</div></div>
          <div class="kpi-sm"><div class="k-label">Profit factor</div><div class="k-val">{summary["profit_factor"]:.2f}</div></div>
          <div class="kpi-sm"><div class="k-label">Win rate</div><div class="k-val">{summary["win_rate"]*100:.1f}%</div></div>
          <div class="kpi-sm"><div class="k-label">Expectancy</div><div class="k-val">${summary["expectancy"]:.0f}</div></div>
          <div class="kpi-sm"><div class="k-label">Max drawdown</div><div class="k-val" style="color:var(--loss)">{summary["max_drawdown_pct"]*100:.2f}%</div></div>
          <div class="kpi-sm"><div class="k-label">Sharpe/trade*</div><div class="k-val">{summary["overall_sharpe_per_trade"]:.3f}</div></div>
        </div>
        <div class="chart-pair">
          <div class="chart-card">
            <div class="chart-label">Equity curve</div>
            {equity_svg}
            <div class="chart-figs"><span>${summary["starting_nav"]:,.0f}</span><span style="color:var(--gain)">${summary["ending_equity"]:,.0f}</span></div>
          </div>
          <div class="chart-card">
            <div class="chart-label">Drawdown</div>
            {dd_svg}
            <div class="chart-figs"><span>0%</span><span style="color:var(--loss)">{summary["max_drawdown_pct"]*100:.2f}%</span></div>
          </div>
        </div>
        <div class="panel-note" style="padding:.9rem 0 0;">*Per-trade return-on-risk basis, not annualized &mdash; this strategy trades discrete events, not a fixed calendar cadence. Full rolling series (30/50-trade PnL, rolling win-rate/Sharpe/Sortino/profit-factor, monthly heatmap, PnL histogram) in <code>output/analytics/performance.json</code>.</div>
      </div>
    </div>

    <div class="panel" style="margin-top:1rem;">
      <div class="panel-head"><h2 style="font-size:.95rem;">Decision funnel</h2><span class="meta mono">2,611 candidates evaluated</span></div>
      <div class="panel-body" style="padding-top:.8rem;">
        <div class="funnel">
{funnel_html}        </div>
        <div class="panel-note" style="padding:.9rem 0 0;"><b>VRP-richness is the only real gate</b> in this pipeline &mdash; liquidity never binds, the tail-risk veto rarely binds (6.4%), and once a candidate clears all three layers, sizing funds it 100% of the time in both structures.</div>
      </div>
    </div>

    <div class="panel" style="margin-top:1rem;">
      <div class="panel-head"><h2 style="font-size:.95rem;">Feature importance</h2><span class="meta mono">logistic coefficients, standardized &middot; test AUC 0.671</span></div>
      <div class="panel-body" style="padding-top:.8rem;">
        <div class="sweep-rows">
{fi_html}        </div>
        <div class="panel-note" style="padding:.9rem 0 0;">Consistent across 4 independent methods (logistic, permutation importance, mutual information, GBM): <code>win_prob</code> and <code>richness_z</code> dominate, exactly as the composite score assumes. GBM showed real overfitting on this dataset size (0.95 train vs. 0.65 test AUC) &mdash; its own ranking is directional support only, not independent confirmation. Full ROC curves and all 4 rankings in <code>output/analytics/feature_importance.json</code>.</div>
      </div>
    </div>

    <div class="panel" style="margin-top:1rem;">
      <div class="panel-head"><h2 style="font-size:.95rem;">Cold-start deep dive &mdash; where the leak actually lives</h2></div>
      <div class="panel-body" style="padding-top:.8rem;">
        <div class="sweep-rows">
{iv_html}        </div>
        <div class="panel-note" style="padding:.9rem 0 0;"><b>Every bucket except 1.0&ndash;1.5 is net positive</b> &mdash; including a 100%-win-rate, $8,978 bucket above 2.5. Recommendation: raise the cold-start minimum IV30/RV30 threshold to exclude that one band specifically, rather than disabling cold-start trading altogether.</div>
      </div>
    </div>

    <div class="panel" style="margin-top:1rem;">
      <div class="panel-head"><h2 style="font-size:.95rem;">Composite score investigation</h2><span class="meta mono">re-ranking the same funded trades</span></div>
      <div class="panel-body scroll-x" style="padding-top:.6rem;">
        <table>
          <thead><tr><th>Cutoff</th><th>Scoring method</th><th class="num">N</th><th class="num">P&amp;L</th><th class="num">Win rate</th><th class="num">PF</th><th class="num">Sharpe/trade</th></tr></thead>
          <tbody>
{cs_rows}          </tbody>
        </table>
      </div>
      <div class="panel-note">The current multiplicative score holds its own at the very top (top 10%, not shown here, slightly favors it) but <b>under-ranks the next tier</b> &mdash; a fitted logistic probability captures meaningfully more P&amp;L and Sharpe in the 20&ndash;25% band. This can only re-rank already-funded trades, not simulate a different selection &mdash; a live backtest re-run with the blended score wired into sizing is the natural next step, not a replacement made from this table alone.</div>
    </div>

    <div class="panel" style="margin-top:1rem;">
      <div class="panel-head"><h2 style="font-size:.95rem;">Regime analysis &mdash; VIX</h2></div>
      <div class="panel-body scroll-x" style="padding-top:.6rem;">
        <table>
          <thead><tr><th>Regime</th><th class="num">Trades</th><th class="num">Win rate</th><th class="num">P&amp;L</th><th class="num">Sharpe/trade</th><th class="num">Sortino/trade</th></tr></thead>
          <tbody>
{vix_rows}          </tbody>
        </table>
      </div>
      <div class="panel-note">Non-monotonic: <b>calm</b> has the best risk-adjusted quality despite the smallest sample; <b>elevated</b> (not crisis) has the worst. Matches earlier research showing IV-crush profitability peaks mid-range, not at either VIX extreme &mdash; a simple "de-risk as VIX rises" rule would be wrong.</div>
    </div>

    <div class="callout-box" style="margin-top:1rem;">
      <h4>Recommended next experiments, in priority order</h4>
      <ul>
        <li><b>Implement the cold-start IV30/RV30 &ge; ~1.5 threshold</b> &mdash; highest confidence, smallest change, largest immediate impact found here.</li>
        <li><b>Test blending the fitted logistic probability into the 10&ndash;25th percentile ranking band</b> via an actual backtest re-run, not just a post-hoc re-rank.</li>
        <li><b>Sweep the hard tail-risk veto ratio, cooldown window, liquidity threshold, and richness threshold</b> one at a time (same methodology as the Kelly-fraction sweep), checking Sharpe/Sortino/worst-trade at each point.</li>
        <li><b>A proper walk-forward rule-mining pass</b> for 2-way feature interactions &mdash; scoped down in this pass given the size of the request; full data pipeline is in place to support it directly.</li>
      </ul>
    </div>
  </section>
'''

with open(DASH_PATH, "r", encoding="utf-8") as f:
    content = f.read()

marker = "  <footer>"
assert marker in content, "footer marker not found"
content = content.replace(marker, section + "\n" + marker)

with open(DASH_PATH, "w", encoding="utf-8") as f:
    f.write(content)

print("Spliced Research & Optimization section into dashboard.")
print(f"New file size: {len(content)} chars")
