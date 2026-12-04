from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from ..models import AGENT, CUSTOMER, CallRecord, Event, Finding
from ..policy import Policy
from ..signals import TurnSignals

HANDOFF_EVENTS = ("transfer_to_human", "end_call", "schedule_callback")


@dataclass
class CallView:
    """Everything a rule may look at for one call, computed once."""

    record: CallRecord
    policy: Policy
    turns: list[TurnSignals]
    events: list[Event]
    findings: list[Finding] = field(default_factory=list)

    @property
    def agent_turns(self) -> list[TurnSignals]:
        return [s for s in self.turns if s.speaker == AGENT]

    @property
    def customer_turns(self) -> list[TurnSignals]:
        return [s for s in self.turns if s.speaker == CUSTOMER]

    def events_of(self, *types: str) -> list[Event]:
        return [e for e in self.events if e.type in types]

    def verified_between(self, after: float, upto: float) -> bool:
        return any(
            e.type == "verify_identity" and e.data.get("ok") is True and after <= e.t <= upto
            for e in self.events
        )

    def agent_turns_after(self, t: float) -> list[TurnSignals]:
        return [s for s in self.turns if s.speaker == AGENT and s.t > t]

    def finding(self, rule_id: str, message: str, sig: TurnSignals | None = None,
                evidence: str = "", detector: str = "rule", t: float | None = None) -> Finding:
        low_conf = sig is not None and sig.conf < self.policy.min_asr_conf
        return Finding(
            rule_id=rule_id,
            severity=self.policy.severity[rule_id],
            message=message,
            turn=sig.index if sig else None,
            t=sig.t if sig else t,
            evidence=evidence or (sig.raw[:200] if sig else ""),
            detector=detector,
            needs_review=low_conf,
        )


Rule = Callable[[CallView], list[Finding]]
