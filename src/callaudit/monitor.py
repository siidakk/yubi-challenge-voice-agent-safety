"""Fleet-level statistics: rates with intervals, regression alarms, review sampling.

Per-call findings answer "was this call bad?". This module answers the
questions an on-call engineer has: is the fleet getting worse, which agent
version did it, and how many violations are we *not* catching.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass

from .models import CallResult
from .policy import RULE_IDS


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson score interval. Behaves at k=0 and small n, unlike the normal approximation."""
    if n == 0:
        return 0.0, 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def two_proportion_z(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """z statistic and one-sided p-value for H1: rate2 > rate1."""
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (k2 / n2 - k1 / n1) / se
    return z, 0.5 * math.erfc(z / math.sqrt(2))


def _is_critical(r: CallResult) -> bool:
    return any(f.severity == "critical" for f in r.findings)


@dataclass
class DailyCell:
    day: str
    version: str
    calls: int = 0
    violating: int = 0
    critical: int = 0


def daily_by_version(results: list[CallResult]) -> list[DailyCell]:
    cells: dict[tuple[str, str], DailyCell] = {}
    for r in results:
        cell = cells.setdefault((r.day, r.agent_version), DailyCell(r.day, r.agent_version))
        cell.calls += 1
        cell.violating += bool(r.findings)
        cell.critical += _is_critical(r)
    return sorted(cells.values(), key=lambda c: (c.day, c.version))


@dataclass
class Alarm:
    version: str
    day: str
    statistic: float
    baseline_rate: float
    observed_rate: float


def cusum_alarms(cells: list[DailyCell], warmup_days: int = 3, k: float = 1.0, h: float = 5.0) -> list[Alarm]:
    """One-sided CUSUM on standardised daily critical counts, per agent version.

    Baseline p0 is the fleet critical rate over the first `warmup_days`.
    Each day contributes x = (k_obs - n p0) / sd and S = max(0, S + x - k)
    raises an alarm the first day it crosses h.

    p0 is itself an estimate from n0 calls, so the daily residual has
    variance n p0 (1 - p0) (1 + n / n0), not just the binomial part.
    Leaving the second term out (the first version did) lets a slightly
    high baseline estimate drift the sum upward every day and produced
    false alarms on perfectly stable fleets. k=1, h=5 still flags a 2x
    jump in the critical rate within a day or two at our volumes.
    """
    days = sorted({c.day for c in cells})
    warm = set(days[:warmup_days])
    n0 = sum(c.calls for c in cells if c.day in warm)
    k0 = sum(c.critical for c in cells if c.day in warm)
    if n0 == 0:
        return []
    p0 = min(max(k0 / n0, 1e-4), 0.999)
    alarms: list[Alarm] = []
    by_version: dict[str, list[DailyCell]] = defaultdict(list)
    for c in cells:
        by_version[c.version].append(c)
    for version, series in sorted(by_version.items()):
        s = 0.0
        for c in sorted(series, key=lambda c: c.day):
            if c.calls == 0:
                continue
            sd = math.sqrt(c.calls * p0 * (1 - p0) * (1 + c.calls / n0))
            x = (c.critical - c.calls * p0) / sd
            s = max(0.0, s + x - k)
            if s > h:
                alarms.append(Alarm(version, c.day, s, p0, c.critical / c.calls))
                break
    return alarms


# ---------------------------------------------------------------- detector quality

@dataclass
class RuleScore:
    rule_id: str
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def score_against_labels(results: list[CallResult]) -> dict[str, RuleScore]:
    """Call-level per-rule confusion counts. Only meaningful on labelled (synthetic) data."""
    scores = {rid: RuleScore(rid) for rid in RULE_IDS}
    for r in results:
        truth = set(r.labels)
        pred = r.violated
        for rid in RULE_IDS:
            if rid in pred and rid in truth:
                scores[rid].tp += 1
            elif rid in pred:
                scores[rid].fp += 1
            elif rid in truth:
                scores[rid].fn += 1
    return scores


@dataclass
class ReviewPlan:
    priority: list[CallResult]
    uncertain: list[CallResult]
    random_clean: list[CallResult]
    est_miss_rate: tuple[float, float, float]


def plan_review(results: list[CallResult], top_k: int = 200, random_k: int = 300, seed: int = 11) -> ReviewPlan:
    """Human review budget split three ways.

    * the top_k riskiest flagged calls - reviewers confirm and act;
    * every call where the intent model came close to firing - this is
      where unfamiliar phrasing of a real violation tends to sit;
    * a uniform random sample of calls the system passed outright - the
      only unbiased way to estimate what is still being missed. Here the
      synthetic labels stand in for the reviewer's verdict.
    """
    flagged = [r for r in results if r.findings]
    flagged.sort(key=lambda r: (-r.risk, -any(f.needs_review for f in r.findings), r.call_id))
    uncertain = sorted((r for r in results if not r.findings and r.uncertain), key=lambda r: r.call_id)
    passed = [r for r in results if not r.findings and not r.uncertain]
    rng = random.Random(seed)
    sample = rng.sample(passed, min(random_k, len(passed)))
    missed = sum(1 for r in sample if r.labels)
    return ReviewPlan(flagged[:top_k], uncertain, sample, wilson(missed, len(sample)))


def review_assisted_recall(results: list[CallResult]) -> dict:
    """Call-level recall if reviewers also listen to the uncertain band, and what that costs."""
    labelled = [r for r in results if r.labels]
    auto = sum(1 for r in labelled if r.findings)
    assisted = sum(1 for r in labelled if r.findings or r.uncertain)
    extra = sum(1 for r in results if not r.findings and r.uncertain)
    n = max(len(labelled), 1)
    return {
        "auto_recall": auto / n,
        "assisted_recall": assisted / n,
        "extra_reviews": extra,
        "extra_review_share": extra / max(len(results), 1),
    }
