"""Audit pipeline: parse -> per-call rules (parallel map) -> cross-call rules (reduce).

Output is a pure function of the input lines, the policy and the model:
results are sorted by call_id and nothing depends on worker scheduling, so
running with 1 worker or 8 gives byte-identical reports.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .classifier import LABELS, IntentModel
from .loader import read_jsonl
from .models import CallRecord, CallResult
from .policy import Policy
from .rules import CALL_RULES, POST_RULES, CallView, contact_frequency
from .signals import analyse_turn


@dataclass
class AuditRun:
    results: list[CallResult]
    quarantined: list[dict] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    n_input: int = 0
    seconds: float = 0.0
    per_call_ms: list[float] = field(default_factory=list)


def audit_call(record: CallRecord, policy: Policy, model: IntentModel | None) -> CallResult:
    warnings: list[str] = []
    order = sorted(range(len(record.turns)), key=lambda i: (record.turns[i].t, i))
    if order != list(range(len(record.turns))):
        warnings.append("turns arrived out of time order and were re-sorted")
    turns = [record.turns[i] for i in order]
    last4 = record.account.last4 if record.account else None
    signals = [
        analyse_turn(i, t, model, policy.company_names, record.started_at.year, last4)
        for i, t in enumerate(turns)
    ]
    if not turns:
        warnings.append("empty transcript")
    view = CallView(record=record, policy=policy, turns=signals,
                    events=sorted(record.events, key=lambda e: e.t))
    for rule in CALL_RULES:
        view.findings.extend(rule(view))
    for rule in POST_RULES:
        view.findings.extend(rule(view))
    view.findings.sort(key=lambda f: (f.t if f.t is not None else -1.0, f.rule_id, f.message))
    uncertain = _near_misses(signals, model, policy.uncertain_margin)
    return CallResult(
        call_id=record.call_id,
        customer_id=record.customer_id,
        agent_version=record.agent_version,
        campaign=record.campaign,
        day=record.day,
        started_at=record.started_at.isoformat(),
        findings=view.findings,
        labels=record.labels,
        n_turns=len(turns),
        warnings=warnings,
        uncertain=uncertain,
    )


def _near_misses(signals, model: IntentModel | None, margin: float) -> list[str]:
    """Turns where the model was close to firing but did not.

    The intent model is precise but misses wording it has never seen. A
    probability just under the threshold is the cheapest signal that a
    human should listen to the call, so those calls join the review queue.
    """
    if model is None or margin <= 0:
        return []
    out = []
    for s in signals:
        for label, p in s.probs.items():
            th = float(model.thresholds[LABELS.index(label)])
            if label not in s.intents and th - margin <= p < th:
                out.append(f"turn {s.index}: {label} p={p:.2f}")
    return out


# ---------------------------------------------------------------- workers

_W_POLICY: Policy | None = None
_W_MODEL: IntentModel | None = None


def _init_worker(policy_path: str, model_path: str | None) -> None:
    global _W_POLICY, _W_MODEL
    _W_POLICY = Policy.load(policy_path)
    _W_MODEL = IntentModel.load(Path(model_path)) if model_path else None


def _audit_chunk(chunk: list[tuple[int, str]]):
    out = []
    for line_no, line in chunk:
        for _, rec, err in read_jsonl([line]):
            if err is not None:
                out.append((line_no, None, err, 0.0))
            else:
                t0 = time.perf_counter()
                res = audit_call(rec, _W_POLICY, _W_MODEL)
                out.append((line_no, res, None, (time.perf_counter() - t0) * 1000))
    return out


def _chunks(lines: Iterable[str], size: int):
    buf: list[tuple[int, str]] = []
    for n, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        buf.append((n, line))
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def run_audit(lines: Iterable[str], policy_path: str | Path, model_path: str | Path | None,
              workers: int = 1, chunk_size: int = 250) -> AuditRun:
    policy_path = str(policy_path)
    model_path = str(model_path) if model_path else None
    t0 = time.perf_counter()
    if workers <= 1:
        _init_worker(policy_path, model_path)
        raw = [item for chunk in _chunks(lines, chunk_size) for item in _audit_chunk(chunk)]
    else:
        ctx = mp.get_context("spawn")  # same behaviour on Linux, macOS and Windows
        with ctx.Pool(workers, initializer=_init_worker, initargs=(policy_path, model_path)) as pool:
            raw = [item for part in pool.imap(_audit_chunk, _chunks(lines, chunk_size)) for item in part]

    raw.sort(key=lambda x: x[0])  # input order decides which duplicate wins
    seen: set[str] = set()
    run = AuditRun(results=[], n_input=len(raw))
    for line_no, res, err, ms in raw:
        if err is not None:
            run.quarantined.append({"line": line_no, "reason": err})
        elif res.call_id in seen:
            run.duplicates.append(res.call_id)
        else:
            seen.add(res.call_id)
            run.results.append(res)
            run.per_call_ms.append(ms)

    contact_frequency(run.results, Policy.load(policy_path))
    for r in run.results:
        r.findings.sort(key=lambda f: (f.t if f.t is not None else -1.0, f.rule_id, f.message))
    run.results.sort(key=lambda r: r.call_id)
    run.seconds = time.perf_counter() - t0
    if run.n_input != len(run.results) + len(run.quarantined) + len(run.duplicates):
        raise RuntimeError("record accounting is off: some input lines were lost")
    return run
