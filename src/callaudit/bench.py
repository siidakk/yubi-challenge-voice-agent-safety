"""Throughput benchmarks: repeated runs, scaling, and pathological workloads.

A single timing is an anecdote, so every throughput number here is the mean
of several runs with a 95% confidence interval (Student t, small n). The
scaling series checks that cost grows linearly with volume, and the stress
profile feeds calls that are 40x longer than normal or carry a 20,000-char
turn, to make sure no input shape blows up per-call latency.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np

from .engine import run_audit
from .synth import GenConfig, TrafficGenerator, write_jsonl

# two-sided 95% Student t critical values by degrees of freedom
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def mean_ci(xs: list[float]) -> dict:
    n = len(xs)
    mean = statistics.fmean(xs)
    if n < 2:
        return {"n": n, "mean": mean, "std": 0.0, "ci95": [mean, mean]}
    sd = statistics.stdev(xs)
    half = _T95.get(n - 1, 1.96) * sd / math.sqrt(n)
    return {"n": n, "mean": mean, "std": sd, "ci95": [mean - half, mean + half]}


def _timed(lines: list[str], policy, model, workers: int) -> dict:
    run = run_audit(lines, policy, model, workers=workers)
    lat = np.array(run.per_call_ms)
    return {"calls": len(run.results), "seconds": run.seconds,
            "calls_per_sec": len(run.results) / run.seconds,
            "p50_ms": float(np.percentile(lat, 50)), "p99_ms": float(np.percentile(lat, 99)),
            "max_ms": float(lat.max())}


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def stress_records(seed: int, n: int) -> list[str]:
    """Normal calls bent out of shape: very long, very wordy, and both at once."""
    rng = random.Random(seed)
    base = list(TrafficGenerator(GenConfig(seed=seed, days=1, calls_per_day=n)).generate())
    out = []
    for i, rec in enumerate(base):
        rec.pop("_tags", None)
        kind = i % 3
        if kind in (0, 2):  # 40x the turns: a call that never ends
            turns, t = [], 0.0
            for _ in range(40):
                for turn in rec["turns"]:
                    t += 3.0
                    turns.append({**turn, "t": t})
            rec["turns"] = turns
        if kind in (1, 2):  # one enormous turn, e.g. an ASR loop
            filler = " ".join(rng.choice(["umm", "haan", "payment", "please", "okay", "one", "two"])
                              for _ in range(3500))
            rec["turns"].append({"speaker": "agent", "text": filler[:20000], "t": 1e6, "conf": 0.5})
        out.append(json.dumps(rec))
    return out


def run_benchmarks(out: Path, policy, model_path: Path, workers: int, calls: int = 100_000,
                   repeats: int = 5, seed: int = 99, quick: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"workers": workers, "repeats": repeats}

    data = out / "bench_calls.jsonl"
    t0 = time.perf_counter()
    write_jsonl(data, GenConfig(seed=seed, days=7, calls_per_day=calls // 7))
    lines = _lines(data)
    report["generated_calls"] = len(lines)
    report["generate_seconds"] = time.perf_counter() - t0
    print(f"generated {len(lines):,} calls in {report['generate_seconds']:.1f}s")

    runs = []
    for i in range(repeats):
        r = _timed(lines, policy, model_path, workers)
        runs.append(r)
        print(f"  run {i + 1}/{repeats}: {r['calls_per_sec']:,.0f} calls/s, p99 {r['p99_ms']:.2f} ms")
    report["parallel"] = {
        "runs": runs,
        "calls_per_sec": mean_ci([r["calls_per_sec"] for r in runs]),
        "seconds": mean_ci([r["seconds"] for r in runs]),
        "p99_ms": mean_ci([r["p99_ms"] for r in runs]),
    }
    single_lines = lines if not quick else lines[: len(lines) // 10]
    single = _timed(single_lines, policy, model_path, 1)
    report["single_worker"] = single
    report["speedup"] = report["parallel"]["calls_per_sec"]["mean"] / single["calls_per_sec"]
    print(f"  1 worker: {single['calls_per_sec']:,.0f} calls/s -> speedup {report['speedup']:.1f}x")

    scaling = []
    for n in ([10_000, 25_000, 50_000, len(lines)] if not quick else [2_000, 5_000, 10_000]):
        r = _timed(lines[:n], policy, model_path, workers)
        scaling.append({"calls": n, "seconds": r["seconds"], "calls_per_sec": r["calls_per_sec"]})
        print(f"  scaling {n:>7,}: {r['seconds']:.1f}s ({r['calls_per_sec']:,.0f}/s)")
    # least-squares fit seconds = a + b * calls; linear cost means a small intercept and good fit
    x = np.array([s["calls"] for s in scaling], dtype=float)
    y = np.array([s["seconds"] for s in scaling])
    b, a = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (a + b * x)) ** 2) / np.sum((y - y.mean()) ** 2)
    report["scaling"] = {"points": scaling, "ms_per_call": b * 1000, "fixed_seconds": a, "r2": float(r2)}
    print(f"  linear fit: {b * 1000:.3f} ms/call + {a:.2f}s startup, R^2 = {r2:.4f}")

    stress = stress_records(seed + 1, 300 if quick else 1500)
    r = _timed(stress, policy, model_path, workers)
    normal_p50 = report["parallel"]["runs"][0]["p50_ms"]
    report["stress"] = {**r, "normal_p50_ms": normal_p50}
    print(f"  stress ({len(stress)} pathological calls): p50 {r['p50_ms']:.1f} ms, "
          f"p99 {r['p99_ms']:.1f} ms, max {r['max_ms']:.1f} ms")

    data.unlink(missing_ok=True)
    (out / "bench.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
