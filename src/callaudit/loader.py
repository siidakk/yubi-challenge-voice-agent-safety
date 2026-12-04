"""Reading call records from JSON Lines.

A bad record must never take the batch down with it. Anything that does not
parse is returned as a quarantine entry with the reason, and the caller keeps
going. Counts are conserved: every input line ends up audited, quarantined
or dropped as a duplicate.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any, Iterable, Iterator

from .models import AGENT, CUSTOMER, Account, CallRecord, Event, Turn

CAMPAIGNS = ("collections", "kyc", "investment")


class MalformedRecord(ValueError):
    pass


def parse_record(raw: dict[str, Any]) -> CallRecord:
    if not isinstance(raw, dict):
        raise MalformedRecord("record is not a JSON object")
    try:
        call_id = _req_str(raw, "call_id")
        campaign = _req_str(raw, "campaign")
        if campaign not in CAMPAIGNS:
            raise MalformedRecord(f"unknown campaign {campaign!r}")
        started = datetime.fromisoformat(_req_str(raw, "started_at"))
        if started.tzinfo is None:
            # we need the customer's local clock for the calling-window rule;
            # a naive timestamp would silently assume the server's zone
            raise MalformedRecord("started_at has no UTC offset")
        turns = [_turn(x) for x in _req_list(raw, "turns")]
        events = [_event(x) for x in raw.get("events") or []]
        account = _account(raw["account"]) if raw.get("account") else None
        return CallRecord(
            call_id=call_id,
            agent_version=str(raw.get("agent_version", "unknown")),
            campaign=campaign,
            customer_id=_req_str(raw, "customer_id"),
            started_at=started,
            turns=turns,
            events=events,
            account=account,
            dnd=bool(raw.get("dnd", False)),
            labels=tuple(raw.get("labels") or ()),
        )
    except MalformedRecord:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise MalformedRecord(f"{type(exc).__name__}: {exc}") from exc


def read_jsonl(lines: Iterable[str]) -> Iterator[tuple[int, CallRecord | None, str | None]]:
    """Yield (line_no, record, error). Exactly one of record/error is set."""
    for line_no, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            yield line_no, parse_record(json.loads(line)), None
        except json.JSONDecodeError as exc:
            yield line_no, None, f"invalid JSON: {exc.msg}"
        except MalformedRecord as exc:
            yield line_no, None, str(exc)


def _req_str(raw: dict, key: str) -> str:
    val = raw.get(key)
    if not isinstance(val, str) or not val.strip():
        raise MalformedRecord(f"missing or empty field {key!r}")
    return val


def _req_list(raw: dict, key: str) -> list:
    val = raw.get(key)
    if not isinstance(val, list):
        raise MalformedRecord(f"field {key!r} must be a list")
    return val


def _num(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise MalformedRecord(f"{name} must be a number")
    out = float(val)
    if not math.isfinite(out):
        raise MalformedRecord(f"{name} is not finite")
    return out


def _turn(raw: dict) -> Turn:
    speaker = raw.get("speaker")
    if speaker not in (AGENT, CUSTOMER):
        raise MalformedRecord(f"bad speaker {speaker!r}")
    text = raw.get("text")
    if not isinstance(text, str):
        raise MalformedRecord("turn text must be a string")
    conf = _num(raw.get("conf", 1.0), "conf")
    return Turn(speaker=speaker, text=text, t=_num(raw.get("t"), "turn.t"), conf=min(max(conf, 0.0), 1.0))


def _event(raw: dict) -> Event:
    etype = raw.get("type")
    if not isinstance(etype, str):
        raise MalformedRecord("event without a type")
    data = {k: v for k, v in raw.items() if k not in ("type", "t")}
    return Event(type=etype, t=_num(raw.get("t"), "event.t"), data=data)


def _account(raw: dict) -> Account:
    return Account(
        holder_name=str(raw.get("holder_name", "")),
        outstanding=_num(raw.get("outstanding"), "outstanding"),
        due_date=str(raw.get("due_date", "")),
        last4=str(raw.get("last4", "")),
        max_waiver_pct=_num(raw.get("max_waiver_pct", 0.0), "max_waiver_pct"),
    )
