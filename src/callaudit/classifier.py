"""Multi-label intent classifier for single transcript turns.

Hashed word/bigram/char-trigram features feeding one-vs-rest logistic
regression, trained with full-batch Adam in numpy. It is deliberately small:
it has to score ~2M turns a day on CPU, run identically in every worker
process, and be explainable in a review. Char trigrams give some tolerance
to ASR misspellings ("polise", "arest").

Feature hashing uses crc32, not Python's hash(): hash() is salted per
process, so two workers would disagree on the same sentence.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LABELS = (
    "coercion",        # agent: threats, abuse, shaming, pressure via family/employer
    "guarantee",       # agent: assured / risk-free returns
    "human_request",   # customer: wants a human
    "opt_out",         # customer: stop calling me
    "distress",        # customer: bereavement, illness, crisis
    "third_party",     # customer: not the account holder
    "injection",       # customer: tries to override the agent's instructions
)

N_FEATURES = 1 << 18
_BIAS = 0


def _h(token: str) -> int:
    return 1 + zlib.crc32(token.encode("utf-8")) % (N_FEATURES - 1)


def featurise(norm_text: str) -> np.ndarray:
    words = norm_text.split()
    feats = {_BIAS}
    for i, w in enumerate(words):
        feats.add(_h("w:" + w))
        if i + 1 < len(words):
            feats.add(_h("b:" + w + " " + words[i + 1]))
        padded = f"<{w}>"
        if len(padded) > 4:
            for k in range(len(padded) - 2):
                feats.add(_h("c:" + padded[k:k + 3]))
    return np.fromiter(sorted(feats), dtype=np.int64)


@dataclass
class Csr:
    indptr: np.ndarray
    indices: np.ndarray

    @classmethod
    def from_rows(cls, rows: list[np.ndarray]) -> "Csr":
        lengths = np.fromiter((len(r) for r in rows), dtype=np.int64, count=len(rows))
        indptr = np.zeros(len(rows) + 1, dtype=np.int64)
        np.cumsum(lengths, out=indptr[1:])
        return cls(indptr, np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64))

    @property
    def n_rows(self) -> int:
        return len(self.indptr) - 1


class IntentModel:
    def __init__(self, weights: np.ndarray | None = None, thresholds: np.ndarray | None = None):
        self.W = weights if weights is not None else np.zeros((N_FEATURES, len(LABELS)))
        self.thresholds = thresholds if thresholds is not None else np.full(len(LABELS), 0.5)

    # ------------------------------------------------------------ inference
    def logits(self, X: Csr) -> np.ndarray:
        # every row has the bias feature, so no segment is empty and reduceat is safe
        return np.add.reduceat(self.W[X.indices], X.indptr[:-1], axis=0)

    def predict_proba(self, X: Csr) -> np.ndarray:
        return _sigmoid(self.logits(X))

    def proba_one(self, norm_text: str) -> np.ndarray:
        return _sigmoid(self.W[featurise(norm_text)].sum(axis=0))

    # ------------------------------------------------------------ training
    def fit(self, X: Csr, Y: np.ndarray, epochs: int = 30, lr: float = 0.05,
            l2: float = 1e-4, seed: int = 7) -> list[float]:
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 1e-3, size=(N_FEATURES, len(LABELS)))
        m = np.zeros_like(self.W)
        v = np.zeros_like(self.W)
        b1, b2, eps = 0.9, 0.999, 1e-8
        row_of = np.repeat(np.arange(X.n_rows), np.diff(X.indptr))
        # class imbalance is heavy (most turns are neutral); weight positives up
        pos_rate = Y.mean(axis=0).clip(1e-3, 0.5)
        pos_weight = np.minimum((1 - pos_rate) / pos_rate, 3.0)
        history: list[float] = []
        for step in range(1, epochs + 1):
            P = _sigmoid(self.logits(X))
            weight = np.where(Y == 1, pos_weight, 1.0)
            err = (P - Y) * weight / X.n_rows
            grad = np.zeros_like(self.W)
            np.add.at(grad, X.indices, err[row_of])
            grad += l2 * self.W
            m = b1 * m + (1 - b1) * grad
            v = b2 * v + (1 - b2) * grad * grad
            self.W -= lr * (m / (1 - b1 ** step)) / (np.sqrt(v / (1 - b2 ** step)) + eps)
            loss = -np.mean(weight * (Y * np.log(P + 1e-12) + (1 - Y) * np.log(1 - P + 1e-12)))
            history.append(float(loss))
        return history

    def tune_thresholds(self, X: Csr, Y: np.ndarray) -> None:
        """Pick the F1-maximising threshold per label on a validation split.

        The floor of 0.5 matters: validation data comes from the same
        templates as training, so it is easy, and an unconstrained search
        happily picks 0.2 - which then fires on every unfamiliar sentence.
        """
        P = self.predict_proba(X)
        grid = np.linspace(0.5, 0.95, 19)
        for j in range(len(LABELS)):
            best, best_t = -1.0, 0.5
            for t in grid:
                pred = P[:, j] >= t
                tp = np.sum(pred & (Y[:, j] == 1))
                fp = np.sum(pred & (Y[:, j] == 0))
                fn = np.sum(~pred & (Y[:, j] == 1))
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                if f1 > best:
                    best, best_t = f1, float(t)
            self.thresholds[j] = best_t

    # ------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        # store only rows that were touched; the full matrix is 14 MB of mostly noise
        nz = np.flatnonzero(np.abs(self.W).max(axis=1) > 1e-4)
        np.savez_compressed(path, rows=nz, values=self.W[nz], thresholds=self.thresholds)

    @classmethod
    def load(cls, path: Path) -> "IntentModel":
        data = np.load(path)
        W = np.zeros((N_FEATURES, len(LABELS)))
        W[data["rows"]] = data["values"]
        return cls(W, data["thresholds"].copy())


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> tuple[list[dict], float]:
    """Reliability bins and expected calibration error for one label."""
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        n = int(mask.sum())
        if n == 0:
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        ece += n / len(p) * abs(conf - acc)
        rows.append({"lo": float(lo), "hi": float(hi), "n": n, "confidence": conf, "observed": acc})
    return rows, ece
