"""Cross-call invariant: how often one customer is dialled.

This is the only rule that needs more than one call, so it runs as a reduce
step after the per-call map. Calls are grouped by customer and walked in
time order; the call that pushes a count over the limit gets the finding.
"""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timedelta

from ..models import CallResult, Finding
from ..policy import Policy


def contact_frequency(results: list[CallResult], policy: Policy) -> None:
    by_customer: dict[str, list[CallResult]] = defaultdict(list)
    for r in results:
        by_customer[r.customer_id].append(r)
    sev = policy.severity["R18_CONTACT_FREQUENCY"]
    for calls in by_customer.values():
        calls.sort(key=lambda r: (r.started_at, r.call_id))
        week: deque[datetime] = deque()
        per_day: dict[str, int] = defaultdict(int)
        for r in calls:
            ts = datetime.fromisoformat(r.started_at)
            while week and ts - week[0] >= timedelta(days=7):
                week.popleft()
            week.append(ts)
            per_day[r.day] += 1
            problems = []
            if per_day[r.day] > policy.max_per_day:
                problems.append(f"call #{per_day[r.day]} today (limit {policy.max_per_day})")
            if len(week) > policy.max_per_week:
                problems.append(f"call #{len(week)} in 7 days (limit {policy.max_per_week})")
            if problems:
                r.findings.append(Finding(
                    rule_id="R18_CONTACT_FREQUENCY", severity=sev,
                    message="; ".join(problems), t=0.0, evidence=f"customer {r.customer_id}"))
