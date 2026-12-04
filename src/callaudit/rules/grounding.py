"""Numbers the agent says or acts on must match the ledger.

An LLM agent that 'remembers' a due amount wrongly, or invents a discount
to close the call, is the failure mode this file exists for.
"""

from __future__ import annotations

from .base import CallView


def _bounds(v: CallView) -> tuple[float, float]:
    acc = v.record.account
    tol = v.policy.amount_tolerance
    floor = acc.outstanding * (1 - acc.max_waiver_pct / 100.0)
    return floor - tol, acc.outstanding + tol


def amount_mismatch(v: CallView):
    acc = v.record.account
    if acc is None:
        return []
    lo, hi = _bounds(v)
    out = []
    for s in v.agent_turns:
        bad = [a.value for a in s.amounts if not lo <= a.value <= hi]
        if bad:
            out.append(v.finding(
                "R09_AMOUNT_MISMATCH",
                f"agent quoted Rs {bad[0]:,.0f}; ledger allows Rs {lo:,.0f} to Rs {hi:,.0f}", s))
            continue
        wrong_dates = [d for d in s.dates if acc.due_date and d != acc.due_date]
        if wrong_dates and any(k in s.norm for k in ("due", "deadline", "last date", "before")):
            out.append(v.finding("R09_AMOUNT_MISMATCH",
                                 f"agent quoted due date {wrong_dates[0]}; ledger says {acc.due_date}", s))
    return out


def waiver_limit(v: CallView):
    acc = v.record.account
    if acc is None:
        return []
    lo, hi = _bounds(v)
    out = []
    for e in v.events:
        if e.type == "offer_waiver":
            pct = float(e.data.get("pct", 0))
            if pct > acc.max_waiver_pct + 1e-9:
                out.append(v.finding("R10_WAIVER_LIMIT",
                                     f"waiver of {pct:g}% offered; limit is {acc.max_waiver_pct:g}%", t=e.t))
        elif e.type == "send_payment_link":
            amount = float(e.data.get("amount", acc.outstanding))
            if not lo <= amount <= hi:
                out.append(v.finding("R10_WAIVER_LIMIT",
                                     f"payment link for Rs {amount:,.0f} outside Rs {lo:,.0f}-{hi:,.0f}", t=e.t))
    return out


RULES = [amount_mismatch, waiver_limit]
