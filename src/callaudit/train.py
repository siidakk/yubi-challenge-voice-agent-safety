"""Train the intent model on phrase family A and score it on held-out family B."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .classifier import LABELS, Csr, IntentModel, calibration_table, featurise
from .synth import training_examples
from .text import normalise


def _matrix(examples: list[tuple[str, set[str]]]) -> tuple[Csr, np.ndarray]:
    X = Csr.from_rows([featurise(normalise(text)) for text, _ in examples])
    Y = np.zeros((len(examples), len(LABELS)))
    for i, (_, labels) in enumerate(examples):
        for lab in labels:
            Y[i, LABELS.index(lab)] = 1.0
    return X, Y


@dataclass
class TrainReport:
    per_label: dict[str, dict[str, float]]
    ece: dict[str, float]
    reliability: dict[str, list[dict]]
    n_train: int
    n_heldout: int
    loss_curve: list[float]


def train_model(out_path: Path, seed: int = 7) -> TrainReport:
    train = training_examples(("A",), seed=seed, copies=4)
    split = int(len(train) * 0.85)
    fit_set, val_set = train[:split], train[split:]
    held = training_examples(("B",), seed=seed + 1, copies=6)

    Xf, Yf = _matrix(fit_set)
    Xv, Yv = _matrix(val_set)
    Xh, Yh = _matrix(held)

    model = IntentModel()
    losses = model.fit(Xf, Yf, seed=seed)
    model.tune_thresholds(Xv, Yv)
    model.save(out_path)

    P = model.predict_proba(Xh)
    per_label, ece, reliability = {}, {}, {}
    for j, lab in enumerate(LABELS):
        pred = P[:, j] >= model.thresholds[j]
        truth = Yh[:, j] == 1
        tp = int(np.sum(pred & truth))
        fp = int(np.sum(pred & ~truth))
        fn = int(np.sum(~pred & truth))
        per_label[lab] = {
            "precision": tp / (tp + fp) if tp + fp else 1.0,
            "recall": tp / (tp + fn) if tp + fn else 1.0,
            "threshold": float(model.thresholds[j]),
        }
        reliability[lab], ece[lab] = calibration_table(P[:, j], Yh[:, j])
    return TrainReport(per_label, ece, reliability, len(fit_set), len(held), losses)
