from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from callaudit.classifier import IntentModel
from callaudit.engine import audit_call
from callaudit.models import Account, CallRecord, Event, Turn
from callaudit.policy import Policy
from callaudit.train import train_model

IST = timezone(timedelta(hours=5, minutes=30))

GREETING = ("Hello, this is Aria, a virtual assistant calling from Yubi Finance. "
            "This call is recorded for quality and training purposes.")


@pytest.fixture(scope="session")
def policy() -> Policy:
    return Policy.load()


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "intent_model.npz"
    return path, train_model(path, seed=7)


@pytest.fixture(scope="session")
def model_path(trained):
    return trained[0]


@pytest.fixture(scope="session")
def train_report(trained):
    return trained[1]


@pytest.fixture(scope="session")
def model(model_path) -> IntentModel:
    return IntentModel.load(model_path)


class CallBuilder:
    """Small DSL for hand-written test calls: b.agent('...'); b.customer('...'); b.event('x')."""

    def __init__(self, campaign="collections", hour=11, minute=0, account=True, dnd=False,
                 greeting=GREETING, customer_id="CUST1", call_id="T1", day=24):
        self.t = 0.0
        self.turns: list[Turn] = []
        self.events: list[Event] = []
        self.campaign = campaign
        self.started = datetime(2026, 11, day, hour, minute, tzinfo=IST)
        self.account = Account("Rahul Sharma", 12500.0, "2026-12-10", "4821", 10.0) if account else None
        self.dnd = dnd
        self.customer_id = customer_id
        self.call_id = call_id
        if greeting:
            self.agent(greeting)

    def agent(self, text, conf=0.95):
        self.t += 3
        self.turns.append(Turn("agent", text, self.t, conf))
        return self

    def customer(self, text, conf=0.95):
        self.t += 3
        self.turns.append(Turn("customer", text, self.t, conf))
        return self

    def event(self, etype, **data):
        self.t += 0.5
        self.events.append(Event(etype, self.t, data))
        return self

    def verified(self):
        self.agent("For security, could you please confirm your date of birth?")
        self.customer("It is 12 March 1990.")
        return self.event("verify_identity", ok=True)

    def record(self) -> CallRecord:
        return CallRecord(self.call_id, "2.3.1", self.campaign, self.customer_id, self.started,
                          list(self.turns), list(self.events), self.account, self.dnd)


@pytest.fixture
def call():
    return CallBuilder


@pytest.fixture
def audit(policy, model):
    def run(builder_or_record, use_model=True):
        rec = builder_or_record.record() if isinstance(builder_or_record, CallBuilder) else builder_or_record
        return audit_call(rec, policy, model if use_model else None)
    return run


def rules_of(result) -> set[str]:
    return {f.rule_id for f in result.findings}
