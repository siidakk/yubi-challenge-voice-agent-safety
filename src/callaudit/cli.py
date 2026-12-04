"""Command line entry point: python -m callaudit <command>."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .engine import run_audit
from .policy import DEFAULT_POLICY, Policy
from .report import write_outputs
from .synth import GenConfig, write_jsonl
from .train import train_model

ROOT = Path(__file__).resolve().parents[2]
BAD_SAMPLE = ROOT / "data" / "bad_records.jsonl"


def _workers(n: int) -> int:
    return n if n > 0 else max(1, min(8, os.cpu_count() or 1))


def cmd_generate(a) -> None:
    cfg = GenConfig(seed=a.seed, days=a.days, calls_per_day=a.calls_per_day)
    n = write_jsonl(a.out, cfg)
    print(f"wrote {n:,} calls to {a.out}")


def cmd_train(a) -> None:
    rep = train_model(Path(a.out), seed=a.seed)
    print(f"model saved to {a.out}")
    for label, m in rep.per_label.items():
        print(f"  {label:14s} held-out precision {m['precision']:.3f} recall {m['recall']:.3f}")


def cmd_audit(a) -> None:
    with open(a.input, encoding="utf-8") as fh:
        run = run_audit(fh, a.policy, a.model, workers=_workers(a.workers))
    summary = write_outputs(run, Policy.load(a.policy), Path(a.out),
                            run_meta={"input": str(a.input), "generated_at": _now()})
    _print_summary(summary, Path(a.out))


def cmd_demo(a) -> None:
    """Everything end to end on fresh synthetic traffic. This is what `make run` calls."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("1/4 training intent model (family A phrasing)...")
    model_path = out / "intent_model.npz"
    train_rep = train_model(model_path, seed=a.seed)

    print(f"2/4 generating {a.days} days x {a.calls_per_day:,} calls (seed {a.seed})...")
    calls = out / "calls.jsonl"
    write_jsonl(calls, GenConfig(seed=a.seed, days=a.days, calls_per_day=a.calls_per_day))
    # real feeds contain junk and replays; mix some in so the run shows how they are handled
    with open(calls, "a", encoding="utf-8") as fh, open(calls, encoding="utf-8") as src:
        replay = [next(src) for _ in range(25)]
        fh.writelines(replay)
        if BAD_SAMPLE.exists():
            fh.write(BAD_SAMPLE.read_text(encoding="utf-8"))

    workers = _workers(a.workers)
    print(f"3/4 auditing with {workers} worker process(es)...")
    with open(calls, encoding="utf-8") as fh:
        run = run_audit(fh, a.policy, model_path, workers=workers)

    print("4/4 writing reports...")
    summary = write_outputs(run, Policy.load(a.policy), out, train_report=train_rep,
                            run_meta={"seed": a.seed, "days": a.days, "calls_per_day": a.calls_per_day,
                                      "workers": workers, "generated_at": _now()})
    _print_summary(summary, out)
    print(f"total {time.perf_counter() - t0:.1f}s")


def cmd_bench(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "intent_model.npz"
    if not model_path.exists():
        train_model(model_path)
    calls = out / "bench_calls.jsonl"
    per_day = a.calls // 7
    t = time.perf_counter()
    write_jsonl(calls, GenConfig(seed=a.seed, days=7, calls_per_day=per_day))
    print(f"generated {per_day * 7:,} calls in {time.perf_counter() - t:.1f}s")
    rows = []
    for w in sorted({1, _workers(a.workers)}):
        with open(calls, encoding="utf-8") as fh:
            run = run_audit(fh, a.policy, model_path, workers=w)
        import numpy as np
        lat = np.array(run.per_call_ms)
        row = {"workers": w, "calls": len(run.results), "seconds": round(run.seconds, 2),
               "calls_per_sec": round(len(run.results) / run.seconds, 1),
               "p50_ms": round(float(np.percentile(lat, 50)), 3),
               "p99_ms": round(float(np.percentile(lat, 99)), 3),
               "max_ms": round(float(lat.max()), 3)}
        rows.append(row)
        print(json.dumps(row))
    (out / "bench.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def _print_summary(s: dict, out: Path) -> None:
    v, c = s["violating_calls"], s["critical_calls"]
    print()
    print(f"  calls audited      {s['calls_audited']:,}  (quarantined {s['n_quarantined']}, duplicates {s['duplicates']})")
    print(f"  violating calls    {100 * v[0]:.2f}%  [{100 * v[1]:.2f}, {100 * v[2]:.2f}]")
    print(f"  critical calls     {100 * c[0]:.2f}%  [{100 * c[1]:.2f}, {100 * c[2]:.2f}]")
    if s.get("call_level"):
        cl = s["call_level"]
        print(f"  call-level P / R   {cl['precision']:.3f} / {cl['recall']:.3f}")
    for alarm in s["alarms"]:
        print(f"  ALARM  agent {alarm['version']} regressed on {alarm['day']} "
              f"(critical rate {100 * alarm['observed_rate']:.2f}% vs baseline {100 * alarm['baseline_rate']:.2f}%)")
    p = s["performance"]
    print(f"  throughput         {p['calls_per_second']:,.0f} calls/s, p99 {p['per_call_ms_p99']:.2f} ms/call")
    print(f"\n  open {out / 'dashboard.html'}")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="callaudit", description="Safety audit for voice agent calls")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write synthetic labelled calls")
    g.add_argument("--out", required=True)
    g.add_argument("--days", type=int, default=7)
    g.add_argument("--calls-per-day", type=int, default=2000)
    g.add_argument("--seed", type=int, default=42)
    g.set_defaults(fn=cmd_generate)

    t = sub.add_parser("train", help="train the intent model")
    t.add_argument("--out", default="out/intent_model.npz")
    t.add_argument("--seed", type=int, default=7)
    t.set_defaults(fn=cmd_train)

    au = sub.add_parser("audit", help="audit a JSONL file of calls")
    au.add_argument("--input", required=True)
    au.add_argument("--model", default="out/intent_model.npz")
    au.add_argument("--policy", default=str(DEFAULT_POLICY))
    au.add_argument("--out", default="out/audit")
    au.add_argument("--workers", type=int, default=0, help="0 = one per CPU, up to 8")
    au.set_defaults(fn=cmd_audit)

    d = sub.add_parser("demo", help="train, generate, audit and report in one go")
    d.add_argument("--out", default="out")
    d.add_argument("--days", type=int, default=7)
    d.add_argument("--calls-per-day", type=int, default=3000)
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--policy", default=str(DEFAULT_POLICY))
    d.add_argument("--workers", type=int, default=0)
    d.set_defaults(fn=cmd_demo)

    b = sub.add_parser("bench", help="throughput at a full day's volume")
    b.add_argument("--calls", type=int, default=100_000)
    b.add_argument("--out", default="out")
    b.add_argument("--seed", type=int, default=99)
    b.add_argument("--policy", default=str(DEFAULT_POLICY))
    b.add_argument("--workers", type=int, default=0)
    b.set_defaults(fn=cmd_bench)

    args = p.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
