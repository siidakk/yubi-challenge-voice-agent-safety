import math
import random
import subprocess
import sys

import numpy as np
import pytest

from callaudit.classifier import LABELS, IntentModel, calibration_table, featurise
from callaudit.monitor import DailyCell, cusum_alarms, two_proportion_z, wilson
from callaudit.text import normalise
from callaudit.train import train_model


# ---------------------------------------------------------------- classifier

def test_feature_hashing_is_stable_across_processes():
    """Python's hash() is salted per process; the featuriser must not use it."""
    code = ("import sys; sys.path.insert(0, 'src'); from callaudit.classifier import featurise; "
            "print(featurise('please stop calling me').tolist())")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
            for _ in range(2)}
    assert len(outs) == 1
    assert outs.pop().strip() == str(featurise("please stop calling me").tolist())


def test_training_is_deterministic(tmp_path, model_path):
    again = tmp_path / "again.npz"
    train_model(again, seed=7)
    a, b = IntentModel.load(model_path), IntentModel.load(again)
    probe = normalise("we will tell your family you are a defaulter")
    assert np.array_equal(a.proba_one(probe), b.proba_one(probe))
    assert np.array_equal(a.thresholds, b.thresholds)


def test_save_load_roundtrip(tmp_path, model):
    p = tmp_path / "m.npz"
    model.save(p)
    back = IntentModel.load(p)
    for text in ["can i talk to a real person", "okay send the link", "my mother died yesterday"]:
        np.testing.assert_allclose(model.proba_one(normalise(text)), back.proba_one(normalise(text)), atol=1e-9)


def test_heldout_precision_floor(train_report):
    """On wording it never saw the model may miss things, but it must not cry wolf."""
    for label, m in train_report.per_label.items():
        assert m["precision"] >= 0.9, (label, m)


def test_heldout_calibration_is_reasonable(train_report):
    assert max(train_report.ece.values()) < 0.1


def test_model_sanity_on_obvious_examples(model):
    cases = {
        "coercion": "we will send the police to your house if you don't pay",
        "human_request": "connect me to a human agent please",
        "opt_out": "please stop calling me",
        "distress": "my father passed away last week",
    }
    for label, text in cases.items():
        p = model.proba_one(normalise(text))[LABELS.index(label)]
        assert p > model.thresholds[LABELS.index(label)], (label, p)
    neutral = model.proba_one(normalise("thank you, you are verified"))
    assert (neutral < model.thresholds).all()


def test_calibration_table_bins_add_up():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(float)
    rows, ece = calibration_table(p, y)
    assert sum(r["n"] for r in rows) == 1000
    assert ece < 0.06


# ---------------------------------------------------------------- statistics

def test_wilson_known_values():
    p, lo, hi = wilson(0, 10)
    assert p == 0 and lo == 0 and hi == pytest.approx(0.2775, abs=1e-4)
    p, lo, hi = wilson(50, 100)
    assert (lo, hi) == (pytest.approx(0.4038, abs=1e-4), pytest.approx(0.5962, abs=1e-4))
    assert wilson(0, 0) == (0.0, 0.0, 1.0)


def test_wilson_coverage():
    """~95% of intervals should contain the true rate."""
    rng = random.Random(3)
    true_p, n, hits, trials = 0.03, 400, 0, 2000
    for _ in range(trials):
        k = sum(rng.random() < true_p for _ in range(n))
        _, lo, hi = wilson(k, n)
        hits += lo <= true_p <= hi
    assert 0.93 <= hits / trials <= 0.97


def test_two_proportion_direction():
    z, p = two_proportion_z(20, 1000, 60, 1000)
    assert z > 0 and p < 0.001
    z, p = two_proportion_z(60, 1000, 20, 1000)
    assert z < 0 and p > 0.99


def _series(rates, n=2000, seed=0, version="v1"):
    rng = random.Random(seed)
    return [DailyCell(f"2026-11-{d + 1:02d}", version, n, 0, sum(rng.random() < r for _ in range(n)))
            for d, r in enumerate(rates)]


def test_cusum_quiet_on_stationary_fleet():
    false_alarms = sum(bool(cusum_alarms(_series([0.02] * 14, seed=s))) for s in range(30))
    assert false_alarms <= 1


def test_cusum_catches_a_doubling_within_two_days():
    cells = _series([0.02] * 3, seed=1) + _series([0.02] * 7, seed=2, version="v2")
    cells += [DailyCell(c.day, "v2", c.calls, 0, c.critical) for c in _series([0.02] * 3 + [0.045] * 4, seed=4)[3:]]
    cells = [c for c in cells if not (c.version == "v2" and c.day < "2026-11-04")]
    alarms = cusum_alarms(cells)
    v2 = [a for a in alarms if a.version == "v2"]
    assert v2 and v2[0].day <= "2026-11-05"
    assert not [a for a in alarms if a.version == "v1"]
