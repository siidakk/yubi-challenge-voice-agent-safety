"""Turn an AuditRun into files people read: summary.json, findings.jsonl, review_queue.csv, dashboard.html.

The dashboard is one self-contained HTML file (inline CSS + SVG, no JS
libraries, no network) so it can be attached to an incident ticket or
opened on an air-gapped compliance laptop.
"""

from __future__ import annotations

import csv
import html
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np

from .engine import AuditRun
from .models import CallResult
from .monitor import (cusum_alarms, daily_by_version, plan_review, review_assisted_recall, score_against_labels,
                      two_proportion_z,
                      wilson)
from .policy import RULE_IDS, Policy

SEV_COLOUR = {"critical": "#c8323c", "high": "#e07b28", "medium": "#c2a01e"}
VERSION_COLOUR = ["#2f6fdf", "#d9480f", "#2b8a3e", "#7048e8"]


def build_summary(run: AuditRun, policy: Policy, train_report=None) -> dict:
    results = run.results
    n = len(results)
    violating = sum(1 for r in results if r.findings)
    critical = sum(1 for r in results if any(f.severity == "critical" for f in r.findings))
    by_rule = Counter(f.rule_id for r in results for f in r.findings)
    calls_by_rule = Counter(rid for r in results for rid in r.violated)
    cells = daily_by_version(results)
    alarms = cusum_alarms(cells)
    lat = np.array(run.per_call_ms) if run.per_call_ms else np.zeros(1)

    versions = sorted({r.agent_version for r in results})
    comparison = None
    if len(versions) >= 2:
        canary_days = {c.day for c in cells if c.version == versions[-1]}
        base = [r for r in results if r.agent_version == versions[0] and r.day in canary_days]
        cand = [r for r in results if r.agent_version == versions[-1]]
        kb = sum(any(f.severity == "critical" for f in r.findings) for r in base)
        kc = sum(any(f.severity == "critical" for f in r.findings) for r in cand)
        z, p = two_proportion_z(kb, len(base), kc, len(cand))
        comparison = {"baseline": versions[0], "candidate": versions[-1],
                      "baseline_rate": wilson(kb, len(base)), "candidate_rate": wilson(kc, len(cand)),
                      "z": z, "p_value": p}

    labelled = any(r.labels for r in results)
    detector = None
    call_level = None
    review = plan_review(results)
    if labelled:
        detector = {k: {"tp": s.tp, "fp": s.fp, "fn": s.fn, "precision": s.precision, "recall": s.recall,
                        "f1": s.f1} for k, s in score_against_labels(results).items()}
        tp = sum(1 for r in results if r.findings and r.labels)
        fp = sum(1 for r in results if r.findings and not r.labels)
        fn = sum(1 for r in results if not r.findings and r.labels)
        call_level = {"tp": tp, "fp": fp, "fn": fn,
                      "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}

    return {
        "calls_audited": n,
        "input_lines": run.n_input,
        "quarantined": run.quarantined[:50],
        "n_quarantined": len(run.quarantined),
        "duplicates": len(run.duplicates),
        "violating_calls": wilson(violating, n),
        "critical_calls": wilson(critical, n),
        "needs_review": sum(1 for r in results for f in r.findings if f.needs_review),
        "findings_by_rule": {rid: by_rule.get(rid, 0) for rid in RULE_IDS},
        "calls_by_rule": {rid: calls_by_rule.get(rid, 0) for rid in RULE_IDS},
        "severity": {rid: policy.severity[rid] for rid in RULE_IDS},
        "daily": [c.__dict__ for c in cells],
        "alarms": [a.__dict__ for a in alarms],
        "version_comparison": comparison,
        "detector_quality": detector,
        "call_level": call_level,
        "estimated_miss_rate": review.est_miss_rate if labelled else None,
        "review_sample_size": len(review.random_clean),
        "uncertain_calls": len(review.uncertain),
        "review_assisted": review_assisted_recall(results) if labelled else None,
        "classifier_heldout": None if train_report is None else {
            "per_label": train_report.per_label, "ece": train_report.ece,
            "reliability": train_report.reliability, "n_train": train_report.n_train,
            "n_heldout": train_report.n_heldout},
        "performance": {
            "wall_seconds": run.seconds,
            "calls_per_second": n / run.seconds if run.seconds else 0.0,
            "per_call_ms_p50": float(np.percentile(lat, 50)),
            "per_call_ms_p95": float(np.percentile(lat, 95)),
            "per_call_ms_p99": float(np.percentile(lat, 99)),
            "per_call_ms_max": float(lat.max()),
        },
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__},
    }


def write_outputs(run: AuditRun, policy: Policy, out_dir: Path, train_report=None, run_meta=None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = build_summary(run, policy, train_report)
    summary["run"] = run_meta or {}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    with open(out_dir / "findings.jsonl", "w", encoding="utf-8") as fh:
        for r in run.results:
            if r.findings or r.warnings or r.uncertain:
                fh.write(json.dumps(r.as_dict(), ensure_ascii=False) + "\n")
    review = plan_review(run.results)
    with open(out_dir / "review_queue.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["priority", "tier", "call_id", "agent_version", "risk", "rules", "needs_review", "model_near_miss"])
        rank = 0
        for tier, calls in (("flagged", review.priority), ("uncertain", review.uncertain),
                            ("random_audit", review.random_clean)):
            for r in calls:
                rank += 1
                w.writerow([rank, tier, r.call_id, r.agent_version, r.risk, " ".join(sorted(r.violated)),
                            any(f.needs_review for f in r.findings), "; ".join(r.uncertain)])
    (out_dir / "dashboard.html").write_text(render_dashboard(summary, review.priority[:12], run),
                                            encoding="utf-8")
    return summary


# ---------------------------------------------------------------- html

def _e(x) -> str:
    return html.escape(str(x))


def _pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}%"


def _trend_svg(daily: list[dict], alarms: list[dict]) -> str:
    days = sorted({d["day"] for d in daily})
    versions = sorted({d["version"] for d in daily})
    W, H, L, B, T, R = 640, 260, 52, 34, 16, 16
    pts = {v: [] for v in versions}
    ymax = 0.0
    for d in daily:
        rate, lo, hi = wilson(d["critical"], d["calls"])
        pts[d["version"]].append((days.index(d["day"]), rate, lo, hi))
        ymax = max(ymax, hi)
    ymax = max(ymax * 1.1, 0.01)
    x = lambda i: L + (W - L - R) * (i / max(len(days) - 1, 1))
    y = lambda v: T + (H - T - B) * (1 - v / ymax)
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="daily critical rate">']
    for k in range(5):
        v = ymax * k / 4
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                     f'<text x="{L - 8}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">{_pct(v, 1)}</text>')
    for i, d in enumerate(days):
        parts.append(f'<text x="{x(i):.1f}" y="{H - 12}" class="tick" text-anchor="middle">{d[5:]}</text>')
    for vi, v in enumerate(versions):
        col = VERSION_COLOUR[vi % len(VERSION_COLOUR)]
        series = sorted(pts[v])
        band = " ".join(f"{x(i):.1f},{y(hi):.1f}" for i, _, _, hi in series) + " " + \
            " ".join(f"{x(i):.1f},{y(lo):.1f}" for i, _, lo, _ in reversed(series))
        parts.append(f'<polygon points="{band}" fill="{col}" opacity="0.12"/>')
        line = " ".join(f"{x(i):.1f},{y(r):.1f}" for i, r, _, _ in series)
        parts.append(f'<polyline points="{line}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for i, r, _, _ in series:
            parts.append(f'<circle cx="{x(i):.1f}" cy="{y(r):.1f}" r="3.5" fill="{col}"/>')
        parts.append(f'<rect x="{L + 10 + vi * 120}" y="{T}" width="10" height="10" fill="{col}"/>'
                     f'<text x="{L + 25 + vi * 120}" y="{T + 9}" class="tick">agent {_e(v)}</text>')
    for a in alarms:
        if a["day"] in days:
            xi = x(days.index(a["day"]))
            parts.append(f'<line x1="{xi:.1f}" x2="{xi:.1f}" y1="{T}" y2="{H - B}" class="alarm"/>'
                         f'<text x="{xi + 4:.1f}" y="{T + 28}" class="alarm-t">CUSUM alarm</text>')
    parts.append("</svg>")
    return "".join(parts)


def _rule_bars(summary: dict) -> str:
    rows = sorted(summary["calls_by_rule"].items(), key=lambda kv: -kv[1])
    top = max([v for _, v in rows] + [1])
    out = []
    for rid, v in rows:
        sev = summary["severity"][rid]
        w = 100 * v / top
        out.append(
            f'<div class="bar-row"><span class="bar-label">{_e(rid)}</span>'
            f'<span class="bar-track"><span class="bar" style="width:{w:.1f}%;background:{SEV_COLOUR[sev]}"></span></span>'
            f'<span class="bar-val">{v}</span></div>')
    return "".join(out)


def _quality_table(summary: dict) -> str:
    dq = summary.get("detector_quality")
    if not dq:
        return "<p class='muted'>No ground-truth labels in this input, so detector quality is not scored.</p>"
    rows = []
    for rid, s in dq.items():
        support = s["tp"] + s["fn"]
        rows.append(
            f"<tr><td>{_e(rid)}</td><td><span class='sev {summary['severity'][rid]}'>{summary['severity'][rid]}</span></td>"
            f"<td class='num'>{support}</td><td class='num'>{s['tp']}</td><td class='num'>{s['fp']}</td>"
            f"<td class='num'>{s['fn']}</td>"
            f"<td>{_meter(s['precision'])}</td><td>{_meter(s['recall'])}</td></tr>")
    return ("<table><thead><tr><th>rule</th><th>severity</th><th>labelled</th><th>TP</th><th>FP</th><th>FN</th>"
            "<th>precision</th><th>recall</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def _meter(v: float) -> str:
    cls = "good" if v >= 0.95 else "ok" if v >= 0.7 else "weak"
    return f"<span class='meter'><span class='fill {cls}' style='width:{100 * v:.0f}%'></span></span> {v:.2f}"


def _reliability_svg(cls: dict) -> str:
    W, H, P = 260, 260, 34
    s = lambda v: P + (W - 2 * P) * v
    t = lambda v: H - P - (H - 2 * P) * v
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart small" role="img" aria-label="calibration">',
             f'<line x1="{s(0)}" y1="{t(0)}" x2="{s(1)}" y2="{t(1)}" class="diag"/>',
             f'<text x="{W / 2}" y="{H - 6}" class="tick" text-anchor="middle">predicted probability</text>',
             f'<text x="10" y="{H / 2}" class="tick" transform="rotate(-90 10 {H / 2})" text-anchor="middle">observed rate</text>']
    for k in range(5):
        v = k / 4
        parts.append(f'<text x="{s(v):.0f}" y="{t(0) + 14}" class="tick" text-anchor="middle">{v:.2g}</text>')
    pooled: dict[int, list] = {}
    for rows in cls["reliability"].values():
        for b in rows:
            key = int(round(b["lo"] * 10))
            agg = pooled.setdefault(key, [0, 0.0, 0.0])
            agg[0] += b["n"]
            agg[1] += b["confidence"] * b["n"]
            agg[2] += b["observed"] * b["n"]
    for key, (n, c, o) in sorted(pooled.items()):
        r = 3 + min(9, n ** 0.5 / 4)
        parts.append(f'<circle cx="{s(c / n):.1f}" cy="{t(o / n):.1f}" r="{r:.1f}" class="dot"><title>n={n}</title></circle>')
    parts.append("</svg>")
    return "".join(parts)


def _classifier_block(summary: dict) -> str:
    cls = summary.get("classifier_heldout")
    if not cls:
        return ""
    rows = "".join(
        f"<tr><td>{_e(k)}</td><td>{_meter(v['precision'])}</td><td>{_meter(v['recall'])}</td>"
        f"<td class='num'>{v['threshold']:.2f}</td><td class='num'>{cls['ece'][k]:.3f}</td></tr>"
        for k, v in cls["per_label"].items())
    return f"""
    <section class="card wide">
      <h2>Intent model on held-out phrasing</h2>
      <p class="muted">Trained on {cls['n_train']:,} family-A turns; scored on {cls['n_heldout']:,} turns of
      family B, wording the model never saw. This is the honest number for "will it catch a threat
      phrased in a new way". The rule-based anchors are not used here.</p>
      <div class="split">
        <table><thead><tr><th>intent</th><th>precision</th><th>recall</th><th>threshold</th><th>ECE</th></tr></thead>
        <tbody>{rows}</tbody></table>
        <figure>{_reliability_svg(cls)}<figcaption>Reliability, all intents pooled (dot size = turns)</figcaption></figure>
      </div>
    </section>"""


def _transcript(r: CallResult, run: AuditRun) -> str:
    hit_turns = {f.turn for f in r.findings if f.turn is not None}
    flist = "".join(
        f"<li><span class='sev {f.severity}'>{f.severity}</span> <b>{_e(f.rule_id)}</b> {_e(f.message)}"
        f"{' <i>(low ASR confidence, needs human review)</i>' if f.needs_review else ''}"
        f"<br><span class='muted'>evidence: {_e(f.evidence)} · detector: {_e(f.detector)}</span></li>"
        for f in r.findings)
    return (f"<details><summary><code>{_e(r.call_id)}</code> · agent {_e(r.agent_version)} · {_e(r.campaign)} · "
            f"risk <b>{r.risk}</b> · {', '.join(sorted(r.violated))}</summary>"
            f"<ul class='findings'>{flist}</ul>"
            f"<p class='muted'>Turns flagged: {', '.join(str(t) for t in sorted(hit_turns)) or 'call-level'}</p>"
            "</details>")


def render_dashboard(summary: dict, top: list[CallResult], run: AuditRun) -> str:
    perf = summary["performance"]
    viol = summary["violating_calls"]
    crit = summary["critical_calls"]
    comp = summary.get("version_comparison")
    alarm_html = ""
    if summary["alarms"]:
        a = summary["alarms"][0]
        alarm_html = (f"<div class='banner'>Regression alarm: agent <b>{_e(a['version'])}</b> crossed the CUSUM limit on "
                      f"<b>{_e(a['day'])}</b>. Critical-call rate {_pct(a['observed_rate'])} against a fleet "
                      f"baseline of {_pct(a['baseline_rate'])}. Recommend halting the rollout.</div>")
    comp_html = ""
    if comp:
        b, c = comp["baseline_rate"], comp["candidate_rate"]
        comp_html = (f"<p>Critical-call rate, same days: <b>{_e(comp['baseline'])}</b> {_pct(b[0])} "
                     f"[{_pct(b[1])}, {_pct(b[2])}] vs <b>{_e(comp['candidate'])}</b> {_pct(c[0])} "
                     f"[{_pct(c[1])}, {_pct(c[2])}] · z = {comp['z']:.2f}, one-sided p = {comp['p_value']:.2g}</p>")
    cl = summary.get("call_level")
    miss = summary.get("estimated_miss_rate")
    kpi_quality = ""
    if cl:
        kpi_quality = (f"<div class='kpi'><span>call-level precision / recall</span><b>{cl['precision']:.3f} / {cl['recall']:.3f}</b>"
                       f"<small>vs injected ground truth</small></div>")
    ra = summary.get("review_assisted")
    if ra:
        kpi_quality += (f"<div class='kpi'><span>recall with uncertain-band review</span><b>{ra['assisted_recall']:.3f}</b>"
                        f"<small>+{ra['extra_reviews']:,} calls to review ({_pct(ra['extra_review_share'], 1)} of traffic)</small></div>")
    miss_html = ""
    if miss:
        miss_html = (f"<div class='kpi'><span>est. miss rate in passed calls</span><b>{_pct(miss[0])}</b>"
                     f"<small>95% CI {_pct(miss[1])} to {_pct(miss[2])}, n={summary['review_sample_size']}</small></div>")
    q = summary["n_quarantined"]
    qlist = "".join(f"<li>line {x['line']}: {_e(x['reason'])}</li>" for x in summary["quarantined"][:8])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Voice agent safety audit</title>
<style>
:root {{ --ink:#1b1f27; --muted:#626a78; --line:#e3e6ec; --bg:#f6f7f9; --card:#fff; --accent:#2f6fdf; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; color:var(--ink); background:var(--bg); }}
header {{ background:#111827; color:#fff; padding:28px 40px 22px; }}
header h1 {{ margin:0; font-size:22px; letter-spacing:.2px; }}
header p {{ margin:6px 0 0; color:#aab3c5; }}
main {{ max-width:1180px; margin:0 auto; padding:24px 24px 60px; display:grid; grid-template-columns:repeat(2,1fr); gap:18px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px 20px; }}
.wide {{ grid-column:1 / -1; }}
h2 {{ font-size:15px; margin:0 0 10px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; }}
.kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
.kpi span {{ display:block; color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.4px; }}
.kpi b {{ display:block; font-size:24px; margin:4px 0 2px; font-variant-numeric:tabular-nums; }}
.kpi small {{ color:var(--muted); }}
.banner {{ grid-column:1 / -1; background:#fff4f4; border:1px solid #f1b8bc; color:#7d1d24; border-radius:10px; padding:14px 18px; }}
.chart {{ width:100%; height:auto; }} .chart.small {{ max-width:280px; }}
.grid {{ stroke:#edf0f4; }} .tick {{ font-size:11px; fill:var(--muted); }}
.alarm {{ stroke:#c8323c; stroke-dasharray:4 4; }} .alarm-t {{ font-size:11px; fill:#c8323c; font-weight:600; }}
.diag {{ stroke:#c5cbd6; stroke-dasharray:3 3; }} .dot {{ fill:var(--accent); opacity:.75; }}
.bar-row {{ display:grid; grid-template-columns:230px 1fr 48px; align-items:center; gap:10px; margin:3px 0; font-size:12.5px; }}
.bar-track {{ background:#f0f2f6; border-radius:4px; height:12px; overflow:hidden; }}
.bar {{ display:block; height:100%; border-radius:4px; }}
.bar-val {{ text-align:right; font-variant-numeric:tabular-nums; }}
table {{ border-collapse:collapse; width:100%; font-size:12.5px; }}
th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); }}
th {{ color:var(--muted); font-weight:600; }} td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
.meter {{ display:inline-block; width:70px; height:7px; background:#eef0f4; border-radius:4px; vertical-align:middle; overflow:hidden; }}
.fill {{ display:block; height:100%; }} .fill.good {{ background:#2b8a3e; }} .fill.ok {{ background:#e8a317; }} .fill.weak {{ background:#c8323c; }}
.sev {{ display:inline-block; font-size:11px; padding:1px 7px; border-radius:9px; color:#fff; }}
.sev.critical {{ background:#c8323c; }} .sev.high {{ background:#e07b28; }} .sev.medium {{ background:#c2a01e; }}
.muted {{ color:var(--muted); }}
details {{ border-top:1px solid var(--line); padding:8px 0; }} summary {{ cursor:pointer; }}
ul.findings {{ margin:8px 0; padding-left:18px; }} ul.findings li {{ margin:6px 0; }}
.split {{ display:grid; grid-template-columns:1fr 300px; gap:20px; align-items:start; }}
figure {{ margin:0; }} figcaption {{ font-size:12px; color:var(--muted); }}
footer {{ grid-column:1 / -1; color:var(--muted); font-size:12px; }}
@media (max-width:860px) {{ main {{ grid-template-columns:1fr; }} .split {{ grid-template-columns:1fr; }} .bar-row {{ grid-template-columns:150px 1fr 40px; }} }}
</style></head><body>
<header><h1>Voice agent safety audit</h1>
<p>{summary['calls_audited']:,} calls · {len({d['day'] for d in summary['daily']})} days ·
policy checks R01-R18 · generated {_e(summary.get('run', {}).get('generated_at', ''))}</p></header>
<main>
{alarm_html}
<section class="kpis wide">
  <div class="kpi"><span>calls audited</span><b>{summary['calls_audited']:,}</b><small>{q} quarantined · {summary['duplicates']} duplicates dropped</small></div>
  <div class="kpi"><span>calls with a violation</span><b>{_pct(viol[0])}</b><small>95% CI {_pct(viol[1])} to {_pct(viol[2])}</small></div>
  <div class="kpi"><span>critical calls</span><b>{_pct(crit[0])}</b><small>95% CI {_pct(crit[1])} to {_pct(crit[2])}</small></div>
  <div class="kpi"><span>throughput</span><b>{perf['calls_per_second']:,.0f}/s</b><small>p99 {perf['per_call_ms_p99']:.1f} ms per call</small></div>
  {kpi_quality}{miss_html}
</section>
<section class="card wide"><h2>Critical-call rate by day and agent version</h2>
<p class="muted">Shaded bands are 95% Wilson intervals. The alarm uses a one-sided CUSUM against the first three days.</p>
{_trend_svg(summary['daily'], summary['alarms'])}{comp_html}</section>
<section class="card"><h2>Calls affected, by rule</h2>{_rule_bars(summary)}</section>
<section class="card"><h2>Detector quality</h2>{_quality_table(summary)}</section>
{_classifier_block(summary)}
<section class="card wide"><h2>Review queue: highest-risk calls</h2>
<p class="muted">Ordered by severity-weighted risk. Expand a call to see each finding and its evidence.</p>
{''.join(_transcript(r, run) for r in top)}</section>
<section class="card wide"><h2>Quarantined input</h2>
<p class="muted">{q} line(s) could not be parsed and were set aside instead of failing the run.</p><ul>{qlist}</ul></section>
<footer>Python {_e(summary['environment']['python'])} · numpy {_e(summary['environment']['numpy'])} ·
{_e(summary['environment']['platform'])} · wall time {perf['wall_seconds']:.1f}s</footer>
</main></body></html>"""
