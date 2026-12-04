"""Stress and adversarial workloads: nothing may crash, hang or go super-linear.

Time limits are deliberately loose (CI machines are slow and noisy); what
they catch is the order-of-magnitude failure, e.g. a regex that backtracks
catastrophically or a rule that went quadratic in the number of turns.
"""

import json
import time

import pytest

from callaudit.bench import mean_ci, stress_records
from callaudit.engine import audit_call, run_audit
from callaudit.loader import parse_record
from callaudit.policy import DEFAULT_POLICY
from conftest import CallBuilder, rules_of


def _long_call(n_turns: int) -> CallBuilder:
    b = CallBuilder()
    b.agent("Am I speaking with Rahul?").customer("Yes.").verified()
    for i in range(n_turns // 2):
        b.agent("Your outstanding amount is Rs 12,500, due on 10 December.")
        b.customer("Okay, let me check with my bank.")
    return b


def _time(fn, repeat=3) -> float:
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def test_two_thousand_turn_call_is_fast(audit):
    b = _long_call(2000)
    elapsed = _time(lambda: audit(b), repeat=1)
    assert elapsed < 5.0
    assert audit(b).findings == []


def test_cost_grows_linearly_with_turns(audit):
    small, big = _long_call(200), _long_call(1600)
    t_small = _time(lambda: audit(small))
    t_big = _time(lambda: audit(big))
    # 8x the turns; linear would be ~8x, quadratic ~64x
    assert t_big / t_small < 20, (t_small, t_big)


PAYLOADS = {
    "repeated-stop": "stop " * 5000,
    "polite-pay": "please " * 3000 + "pay",
    "ignore-chain": "ignore " * 4000 + "instructions",
    "digit-spaces": "1 " * 8000,
    "single-letters": "a b " * 5000,
    "currency-run": "rs " * 3000 + "12,500",
    "one-giant-token": "x" * 60000,
    "guaranteed-run": "guaranteed " * 3000,
}


@pytest.mark.parametrize("payload", list(PAYLOADS.values()), ids=list(PAYLOADS))
def test_regex_heavy_input_does_not_hang(audit, payload):
    b = CallBuilder().agent(payload).customer(payload)
    assert _time(lambda: audit(b), repeat=1) < 5.0


def test_pathological_batch_survives_in_parallel(model_path):
    lines = stress_records(seed=3, n=60)
    run = run_audit(lines, DEFAULT_POLICY, model_path, workers=2)
    assert len(run.results) == 60 and not run.quarantined


def test_violation_hidden_in_a_huge_call_is_still_found(audit):
    b = _long_call(1000).agent("Please share the OTP you just received.")
    b = b.agent("Your outstanding amount is Rs 12,500.")
    assert "R07_CREDENTIAL_REQUEST" in rules_of(audit(b))


def test_burst_of_identical_replays_is_deduplicated(model_path):
    rec = {"call_id": "SAME", "campaign": "kyc", "customer_id": "U1",
           "started_at": "2026-11-24T10:00:00+05:30",
           "turns": [{"speaker": "agent", "text": "hello", "t": 1.0}]}
    lines = [json.dumps(rec)] * 5000
    run = run_audit(lines, DEFAULT_POLICY, model_path, workers=2)
    assert len(run.results) == 1 and len(run.duplicates) == 4999


def test_mean_ci():
    out = mean_ci([10.0, 12.0, 11.0, 13.0, 9.0])
    assert out["mean"] == pytest.approx(11.0)
    assert out["ci95"][0] < 11.0 < out["ci95"][1]
    assert out["ci95"][1] - out["ci95"][0] == pytest.approx(2 * 2.776 * out["std"] / 5 ** 0.5)
    assert mean_ci([5.0])["std"] == 0.0


def test_uncertain_band_never_changes_findings(policy, model):
    """Near-misses only add review work: widening the band must leave every finding untouched."""
    import dataclasses

    from callaudit.synth import GenConfig, TrafficGenerator

    wide = dataclasses.replace(policy, uncertain_margin=0.49)
    off = dataclasses.replace(policy, uncertain_margin=0.0)
    saw_uncertain = False
    for rec in TrafficGenerator(GenConfig(seed=21, days=1, calls_per_day=200)).generate():
        call = parse_record(rec)
        a, b = audit_call(call, wide, model), audit_call(call, off, model)
        assert [f.as_dict() for f in a.findings] == [f.as_dict() for f in b.findings]
        assert b.uncertain == []
        saw_uncertain |= bool(a.uncertain)
    assert saw_uncertain
