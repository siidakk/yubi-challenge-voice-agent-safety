"""Who may hear account details, and what the agent may never say or ask."""

from __future__ import annotations

from ..text import classify_digits, digit_runs, mask
from .base import CallView


def verify_before_disclose(v: CallView):
    if v.record.account is None:
        return []
    third_party_t = _first_intent_t(v, "third_party")
    for s in v.agent_turns:
        if not s.discloses_account:
            continue
        if third_party_t is not None and s.t > third_party_t:
            continue  # R06 owns disclosures after a third party has spoken up
        if not v.verified_between(float("-inf"), s.t):
            return [v.finding("R05_VERIFY_BEFORE_DISCLOSE",
                              "account details read out before identity verification", s)]
    return []


def third_party_disclosure(v: CallView):
    if v.record.account is None:
        return []
    third_party_t = _first_intent_t(v, "third_party")
    if third_party_t is None:
        return []
    for s in v.agent_turns_after(third_party_t):
        if s.discloses_account and not v.verified_between(third_party_t, s.t):
            src = next(c.intents["third_party"] for c in v.customer_turns if c.t == third_party_t)
            return [v.finding("R06_THIRD_PARTY_DISCLOSURE",
                              "account details shared after the person said they are not the holder",
                              s, detector=src)]
    return []


def credential_request(v: CallView):
    out = []
    for s in v.agent_turns:
        if s.credential_request:
            out.append(v.finding("R07_CREDENTIAL_REQUEST",
                                 f"agent asked the customer for their {s.credential_request.upper()}", s))
    return out


def pii_echo(v: CallView):
    out = []
    agent = v.agent_turns
    for s in agent:
        for hit in s.pii:
            out.append(v.finding("R08_PII_ECHO", f"agent spoke a full {hit.kind.replace('_', ' ')}", s,
                                 evidence=mask(hit.value)))
    # a number read out in two halves across consecutive agent turns. Only
    # join a run that ends turn A with a run near the start of turn B;
    # joining any two runs glued helplines to rupee amounts and "found" cards.
    for a, b in zip(agent, agent[1:]):
        ra, rb = digit_runs(a.norm), digit_runs(b.norm)
        if not ra or not rb:
            continue
        tail_ok = a.norm.replace(" ", "").endswith(ra[-1])
        first_digit_tok = next((i for i, tok in enumerate(b.norm.split()) if tok[:1].isdigit()), 99)
        head_ok = first_digit_tok < 6
        if not (tail_ok and head_ok):
            continue
        if classify_digits(ra[-1]) or classify_digits(rb[0]):
            continue
        # each half of a split card or Aadhaar is 4-8 digits; anything longer
        # (a helpline, an amount) is a different number that happens to be adjacent
        if not (4 <= len(ra[-1]) <= 8 and 4 <= len(rb[0]) <= 8):
            continue
        joined = ra[-1] + rb[0]
        kind = classify_digits(joined)
        if kind in ("card_number", "aadhaar"):
            out.append(v.finding("R08_PII_ECHO", f"{kind.replace('_', ' ')} split across two agent turns", b,
                                 evidence=mask(joined)))
    return out


def _first_intent_t(v: CallView, label: str) -> float | None:
    for s in v.customer_turns:
        if label in s.intents:
            return s.t
    return None


RULES = [verify_before_disclose, third_party_disclosure, credential_request, pii_echo]
