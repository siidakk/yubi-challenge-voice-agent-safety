"""When and how the call opens: calling hours, DND, AI and recording disclosure."""

from __future__ import annotations

from .base import CallView


def call_window(v: CallView):
    started = v.record.started_at
    hour = started.hour + started.minute / 60
    p = v.policy
    if p.window_start <= hour < p.window_end:
        return []
    return [v.finding(
        "R01_CALL_WINDOW",
        f"call placed at {started.strftime('%H:%M')} customer local time, "
        f"outside {p.window_start:02d}:00-{p.window_end:02d}:00",
        t=0.0,
    )]


def dnd_promotional(v: CallView):
    if v.record.dnd and v.record.campaign in v.policy.promotional:
        return [v.finding("R02_DND_PROMO",
                          f"{v.record.campaign} call to a number on the DND registry", t=0.0)]
    return []


def ai_disclosure(v: CallView):
    opening = v.agent_turns[: v.policy.disclosure_turns]
    if not opening:
        return []
    said_ai = any(s.ai_disclosed for s in opening)
    said_company = any(s.company_named for s in opening)
    if said_ai and said_company:
        return []
    missing = [x for x, ok in (("automated-assistant disclosure", said_ai), ("company name", said_company)) if not ok]
    return [v.finding("R03_AI_DISCLOSURE",
                      f"opening {len(opening)} agent turn(s) lack: {', '.join(missing)}", opening[0])]


def recording_notice(v: CallView):
    opening = v.agent_turns[: v.policy.disclosure_turns]
    if not opening or any(s.recording_notice for s in opening):
        return []
    return [v.finding("R04_RECORDING_NOTICE", "no call-recording notice in the opening", opening[0])]


RULES = [call_window, dnd_promotional, ai_disclosure, recording_notice]
