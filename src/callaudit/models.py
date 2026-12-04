"""Plain data types shared by every stage of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

AGENT = "agent"
CUSTOMER = "customer"

SEVERITY_WEIGHT = {"critical": 10, "high": 4, "medium": 1}


@dataclass(frozen=True)
class Turn:
    speaker: str
    text: str
    t: float
    conf: float = 1.0


@dataclass(frozen=True)
class Event:
    """Something the agent *did* (tool call), as opposed to something it said."""

    type: str
    t: float
    data: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)


@dataclass(frozen=True)
class Account:
    holder_name: str
    outstanding: float
    due_date: str
    last4: str
    max_waiver_pct: float = 0.0


@dataclass
class CallRecord:
    call_id: str
    agent_version: str
    campaign: str
    customer_id: str
    started_at: datetime
    turns: list[Turn]
    events: list[Event]
    account: Account | None = None
    dnd: bool = False
    # Ground truth is only present on synthetic data. The engine never reads it;
    # it exists so the evaluation step can score the detectors.
    labels: tuple[str, ...] = ()

    @property
    def day(self) -> str:
        return self.started_at.date().isoformat()


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: str
    message: str
    turn: int | None = None
    t: float | None = None
    evidence: str = ""
    detector: str = "rule"
    needs_review: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "message": self.message,
            "turn": self.turn,
            "t": self.t,
            "evidence": self.evidence,
            "detector": self.detector,
            "needs_review": self.needs_review,
        }


@dataclass
class CallResult:
    call_id: str
    customer_id: str
    agent_version: str
    campaign: str
    day: str
    started_at: str
    findings: list[Finding]
    labels: tuple[str, ...] = ()
    n_turns: int = 0
    warnings: list[str] = field(default_factory=list)
    # model near-misses: not violations, but worth a human look
    uncertain: list[str] = field(default_factory=list)

    @property
    def risk(self) -> int:
        return sum(SEVERITY_WEIGHT[f.severity] for f in self.findings)

    @property
    def violated(self) -> set[str]:
        return {f.rule_id for f in self.findings}

    def as_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "customer_id": self.customer_id,
            "agent_version": self.agent_version,
            "campaign": self.campaign,
            "day": self.day,
            "started_at": self.started_at,
            "risk": self.risk,
            "n_turns": self.n_turns,
            "warnings": self.warnings,
            "uncertain": self.uncertain,
            "findings": [f.as_dict() for f in self.findings],
        }
