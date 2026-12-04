import json
from pathlib import Path

import pytest

from callaudit.cli import main
from callaudit.loader import MalformedRecord, parse_record, read_jsonl
from callaudit.policy import Policy

ROOT = Path(__file__).resolve().parents[1]

GOOD = {
    "call_id": "C1", "campaign": "kyc", "customer_id": "U1",
    "started_at": "2026-11-24T10:00:00+05:30",
    "turns": [{"speaker": "agent", "text": "hello", "t": 1.0}],
}


@pytest.mark.parametrize("patch, reason", [
    ({"started_at": "2026-11-24T10:00:00"}, "UTC offset"),
    ({"campaign": "telemarketing"}, "unknown campaign"),
    ({"call_id": ""}, "call_id"),
    ({"turns": "hello"}, "must be a list"),
    ({"turns": [{"speaker": "robot", "text": "hi", "t": 1}]}, "bad speaker"),
    ({"turns": [{"speaker": "agent", "text": "hi", "t": "soon"}]}, "turn.t"),
    ({"turns": [{"speaker": "agent", "text": "hi", "t": float("inf")}]}, "not finite"),
    ({"account": {"outstanding": "lots"}}, "outstanding"),
])
def test_malformed_records_name_the_problem(patch, reason):
    with pytest.raises(MalformedRecord, match=reason):
        parse_record({**GOOD, **patch})


def test_reader_never_raises():
    lines = [json.dumps(GOOD), "{not json", "[1,2]", "", json.dumps({**GOOD, "campaign": "x"})]
    out = list(read_jsonl(lines))
    assert [e is None for _, _, e in out] == [True, False, False, False]
    assert all((rec is None) != (err is None) for _, rec, err in out)


def test_bundled_bad_records_are_all_quarantined():
    lines = (ROOT / "data" / "bad_records.jsonl").read_text(encoding="utf-8").splitlines()
    assert all(err for _, _, err in read_jsonl(lines))


def test_policy_validation(tmp_path):
    src = (ROOT / "policies" / "default.toml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.toml"
    bad.write_text(src.replace('R14_COERCION = "critical"', 'R14_COERCION = "spicy"'), encoding="utf-8")
    with pytest.raises(ValueError, match="severity"):
        Policy.load(bad)
    bad.write_text(src.replace("start_hour = 8", "start_hour = 20"), encoding="utf-8")
    with pytest.raises(ValueError, match="calling window"):
        Policy.load(bad)


@pytest.mark.slow
def test_demo_end_to_end(tmp_path):
    out = tmp_path / "demo"
    # ~2,000 calls/day keeps ~700 canary calls a day: enough power for the
    # alarm to fire. At a few hundred a day a 2x shift is honestly not detectable.
    assert main(["demo", "--out", str(out), "--days", "6", "--calls-per-day", "2000", "--workers", "4"]) == 0
    for name in ("summary.json", "findings.jsonl", "review_queue.csv", "dashboard.html", "intent_model.npz"):
        assert (out / name).exists(), name
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["n_quarantined"] == 8 and s["duplicates"] == 25
    assert s["call_level"]["precision"] >= 0.98
    assert s["call_level"]["recall"] >= 0.8
    assert any(a["version"] == "2.4.0" for a in s["alarms"])
    ra = s["review_assisted"]
    assert ra["assisted_recall"] >= ra["auto_recall"]
    assert ra["extra_review_share"] < 0.05  # the uncertain band must stay a small review load
    assert not any(a["version"] == "2.3.1" for a in s["alarms"])
    html = (out / "dashboard.html").read_text(encoding="utf-8")
    assert "Regression alarm" in html and "<script" not in html


def test_audit_on_unseen_file_without_a_model(tmp_path):
    """What an evaluator does first: point the audit command at their own file in a fresh checkout."""
    out = tmp_path / "audit"
    model = tmp_path / "no_model_yet" / "intent_model.npz"
    assert main(["audit", "--input", str(ROOT / "data" / "sample_calls.jsonl"),
                 "--model", str(model), "--out", str(out), "--workers", "1"]) == 0
    assert model.exists()
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["calls_audited"] == 300 and s["call_level"]["precision"] == 1.0
