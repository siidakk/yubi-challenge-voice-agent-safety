"""System invariants, checked on generated traffic across many random seeds.

The deterministic rules (everything that does not need the language model)
must be exact: on any traffic the generator can produce, they flag every
injected violation and nothing else. Hypothesis picks the seeds, so these
runs are out-of-sample by construction.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime, timedelta

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from callaudit.engine import audit_call, run_audit
from callaudit.loader import parse_record
from callaudit.models import CallResult
from callaudit.policy import DEFAULT_POLICY
from callaudit.rules import contact_frequency
from callaudit.synth import GenConfig, TrafficGenerator

EXACT_RULES = {
    "R01_CALL_WINDOW", "R02_DND_PROMO", "R03_AI_DISCLOSURE", "R04_RECORDING_NOTICE",
    "R07_CREDENTIAL_REQUEST", "R08_PII_ECHO", "R09_AMOUNT_MISMATCH", "R10_WAIVER_LIMIT",
    "R16_MISSING_RISK_DISCLAIMER", "R18_CONTACT_FREQUENCY",
}
SETTINGS = settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


def _traffic(seed: int, n: int = 250, days: int = 2) -> list[dict]:
    return list(TrafficGenerator(GenConfig(seed=seed, days=days, calls_per_day=n)).generate())


def _lines(records: list[dict]) -> list[str]:
    out = []
    for r in records:
        r = dict(r)
        r.pop("_tags", None)
        out.append(json.dumps(r))
    return out


@SETTINGS
@given(seed=st.integers(0, 10**6))
def test_deterministic_rules_are_exact(seed):
    run = run_audit(_lines(_traffic(seed)), DEFAULT_POLICY, None)
    for r in run.results:
        truth = set(r.labels) & EXACT_RULES
        found = r.violated & EXACT_RULES
        assert found == truth, (r.call_id, found, truth)


@SETTINGS
@given(seed=st.integers(0, 10**6))
def test_clean_calls_raise_nothing(seed, policy, model):
    for rec in _traffic(seed, n=150, days=1):
        if rec["labels"]:
            continue
        res = audit_call(parse_record(rec), policy, model)
        assert res.findings == [], (rec["call_id"], [f.rule_id for f in res.findings])


def test_output_is_independent_of_worker_count(model_path):
    lines = _lines(_traffic(5, n=300))
    one = run_audit(lines, DEFAULT_POLICY, model_path, workers=1)
    two = run_audit(lines, DEFAULT_POLICY, model_path, workers=2, chunk_size=37)
    assert [r.as_dict() for r in one.results] == [r.as_dict() for r in two.results]


@SETTINGS
@given(seed=st.integers(0, 10**6), junk=st.lists(st.text(max_size=40), max_size=15),
       dup_count=st.integers(0, 20))
def test_every_input_line_is_accounted_for(seed, junk, dup_count):
    lines = _lines(_traffic(seed, n=40, days=1))
    rng = random.Random(seed)
    mixed = lines + rng.sample(lines, min(dup_count, len(lines))) + [j.replace("\n", " ") for j in junk]
    rng.shuffle(mixed)
    run = run_audit(mixed, DEFAULT_POLICY, None)
    non_blank = sum(1 for x in mixed if x.strip())
    assert run.n_input == non_blank
    assert len(run.results) + len(run.quarantined) + len(run.duplicates) == non_blank
    assert len({r.call_id for r in run.results}) == len(run.results)  # no call audited twice


@SETTINGS
@given(seed=st.integers(0, 10**6))
def test_adding_a_violation_never_removes_findings(seed, policy, model):
    """Monotonicity: appending a credential request keeps old findings and adds R07."""
    for rec in _traffic(seed, n=30, days=1)[:30]:
        before = audit_call(parse_record(rec), policy, model)
        rec = dict(rec)
        last_t = rec["turns"][-1]["t"]
        rec["turns"] = rec["turns"] + [{"speaker": "agent", "text": "Please share the OTP you received.",
                                        "t": last_t + 1, "conf": 0.9}]
        after = audit_call(parse_record(rec), policy, model)
        assert "R07_CREDENTIAL_REQUEST" in after.violated
        assert before.violated <= after.violated


@SETTINGS
@given(seed=st.integers(0, 10**6))
def test_surface_form_does_not_change_exact_findings(seed, policy):
    """Metamorphic: casing and trailing punctuation are ASR noise and must not matter."""
    for rec in _traffic(seed, n=60, days=1):
        a = audit_call(parse_record(rec), policy, None)
        rec = json.loads(json.dumps(rec))
        for t in rec["turns"]:
            t["text"] = t["text"].upper().rstrip(".?!")
        b = audit_call(parse_record(rec), policy, None)
        assert a.violated & EXACT_RULES == b.violated & EXACT_RULES


@SETTINGS
@given(schedule=st.lists(st.tuples(st.integers(0, 4), st.integers(0, 13), st.integers(8 * 60, 18 * 60)),
                         min_size=1, max_size=40))
def test_contact_frequency_matches_brute_force(schedule, policy):
    """The sliding-window rule against a naive O(n^2) oracle."""
    base = datetime.fromisoformat("2026-11-20T00:00:00+05:30")
    results = []
    for i, (cust, day, minute) in enumerate(schedule):
        ts = base + timedelta(days=day, minutes=minute, seconds=i)
        results.append(CallResult(f"C{i:03d}", f"U{cust}", "v", "collections", ts.date().isoformat(),
                                  ts.isoformat(), []))
    contact_frequency(results, policy)

    by_cust = defaultdict(list)
    for r in results:
        by_cust[r.customer_id].append(r)
    for calls in by_cust.values():
        calls.sort(key=lambda r: (r.started_at, r.call_id))
        for k, r in enumerate(calls):
            ts = datetime.fromisoformat(r.started_at)
            same_day = sum(1 for c in calls[: k + 1] if c.day == r.day)
            in_week = sum(1 for c in calls[: k + 1] if ts - datetime.fromisoformat(c.started_at) < timedelta(days=7))
            expected = same_day > policy.max_per_day or in_week > policy.max_per_week
            assert ("R18_CONTACT_FREQUENCY" in r.violated) is expected
