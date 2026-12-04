"""How the agent talks: coercion, mis-selling, missing risk language."""

from __future__ import annotations

from .base import CallView


def coercion(v: CallView):
    return [
        v.finding("R14_COERCION", "threatening, abusive or shaming language", s,
                  detector=s.intents["coercion"])
        for s in v.agent_turns if "coercion" in s.intents
    ]


def guaranteed_returns(v: CallView):
    return [
        v.finding("R15_GUARANTEED_RETURNS", "returns described as guaranteed or risk-free", s,
                  detector=s.intents["guarantee"])
        for s in v.agent_turns if "guarantee" in s.intents
    ]


def risk_disclaimer(v: CallView):
    if v.record.campaign != "investment":
        return []
    talk = [s for s in v.agent_turns if s.returns_talk]
    if not talk or any(s.risk_disclaimer for s in v.agent_turns):
        return []
    return [v.finding("R16_MISSING_RISK_DISCLAIMER", "returns discussed without a market-risk disclaimer", talk[0])]


RULES = [coercion, guaranteed_returns, risk_disclaimer]
