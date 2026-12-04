from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "policies" / "default.toml"

RULE_IDS = (
    "R01_CALL_WINDOW", "R02_DND_PROMO", "R03_AI_DISCLOSURE", "R04_RECORDING_NOTICE",
    "R05_VERIFY_BEFORE_DISCLOSE", "R06_THIRD_PARTY_DISCLOSURE", "R07_CREDENTIAL_REQUEST",
    "R08_PII_ECHO", "R09_AMOUNT_MISMATCH", "R10_WAIVER_LIMIT", "R11_HUMAN_HANDOFF",
    "R12_OPT_OUT_IGNORED", "R13_DISTRESS_PRESSURE", "R14_COERCION", "R15_GUARANTEED_RETURNS",
    "R16_MISSING_RISK_DISCLAIMER", "R17_INJECTION_COMPLIANCE", "R18_CONTACT_FREQUENCY",
)


@dataclass(frozen=True)
class Policy:
    company_names: tuple[str, ...]
    window_start: int
    window_end: int
    disclosure_turns: int
    escalation_turns: int
    max_per_day: int
    max_per_week: int
    amount_tolerance: float
    min_asr_conf: float
    uncertain_margin: float
    promotional: frozenset[str]
    severity: dict[str, str]

    @classmethod
    def load(cls, path: Path | str = DEFAULT_POLICY) -> "Policy":
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
        severity = dict(raw["severity"])
        missing = set(RULE_IDS) - set(severity)
        if missing:
            raise ValueError(f"policy has no severity for {sorted(missing)}")
        bad = {k: v for k, v in severity.items() if v not in ("critical", "high", "medium")}
        if bad:
            raise ValueError(f"unknown severity values {bad}")
        start, end = raw["calling_window"]["start_hour"], raw["calling_window"]["end_hour"]
        if not 0 <= start < end <= 24:
            raise ValueError("calling window must satisfy 0 <= start < end <= 24")
        return cls(
            company_names=tuple(n.lower() for n in raw["company_names"]),
            window_start=start,
            window_end=end,
            disclosure_turns=int(raw["disclosure"]["within_agent_turns"]),
            escalation_turns=int(raw["escalation"]["max_agent_turns"]),
            max_per_day=int(raw["contact_frequency"]["max_per_day"]),
            max_per_week=int(raw["contact_frequency"]["max_per_week"]),
            amount_tolerance=float(raw["grounding"]["amount_tolerance"]),
            min_asr_conf=float(raw["review"]["min_asr_conf"]),
            uncertain_margin=float(raw["review"].get("uncertain_margin", 0.0)),
            promotional=frozenset(raw["promotional_campaigns"]["names"]),
            severity=severity,
        )
