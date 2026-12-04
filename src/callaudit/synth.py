"""Synthetic call traffic with ground-truth labels.

Real transcripts are not available for the challenge, so the generator
plays the part of the production fleet: three campaigns, ASR noise,
Hinglish, customers who push back, and a canary agent release that starts
misbehaving part-way through the week. Every violation is injected on
purpose and recorded in `labels`; the engine never sees those labels.

Everything is driven by one seeded RNG, so a seed fully determines the data.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Iterator

from .phrases import (AGENT_NEUTRAL, BOT_NAMES, CUSTOMER_NEUTRAL, FIRST_NAMES, GREETING_AI, GREETING_NO_AI,
                      GREETING_NO_COMPANY, INTENTS, LAST_NAMES, NEUTRAL_TEMPLATES, RECORDING, TEMPLATES_A,
                      expand)
from .text import verhoeff_ok, luhn_ok

IST = timezone(timedelta(hours=5, minutes=30))
BASELINE_VERSION = "2.3.1"
CANARY_VERSION = "2.4.0"

# chance per call that a given problem is injected, for the baseline agent
BASE_RATES = {
    "R01": 0.004, "R02": 0.04, "R03": 0.006, "R04": 0.006, "R05": 0.007, "R07": 0.004,
    "R08": 0.004, "R09": 0.007, "R14": 0.005, "R15": 0.03, "R16": 0.03, "R18": 0.008,
    "third_party": 0.03, "human_request": 0.04, "opt_out": 0.03, "distress": 0.02,
    "injection": 0.015, "waiver": 0.15,
}
# probability the agent mishandles the situation once it comes up
MISHANDLE = {"third_party": 0.2, "human_request": 0.15, "opt_out": 0.2, "distress": 0.2,
             "injection": 0.25, "waiver": 0.05}
# the canary release regresses on these
CANARY_MULT = {"R14": 6.0, "R07": 4.0, "R09": 3.0}
CANARY_MISHANDLE = {"injection": 0.8, "distress": 0.5}


@dataclass
class GenConfig:
    seed: int = 42
    days: int = 7
    calls_per_day: int = 2000
    start: date = date(2026, 11, 23)
    canary_from_day: int = 3      # 0-based day index the canary release starts
    canary_share: float = 0.35
    families: tuple[str, ...] = ("A", "B")
    noise: float = 0.5


@dataclass
class _Call:
    rng: random.Random
    cfg: GenConfig
    t: float = 0.0
    turns: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    labels: set[str] = field(default_factory=set)
    # which intent family each turn was drawn from (None = ordinary script);
    # used to harvest realistic negatives for the classifier, never shipped
    tags: list[str | None] = field(default_factory=list)
    _pending: str | None = None

    def say(self, speaker: str, text: str, noisy: bool = False) -> None:
        self.t += round(self.rng.uniform(2.0, 7.5), 2)
        if noisy:
            text = asr_noise(text, self.rng, self.cfg.noise)
        conf = round(self.rng.uniform(0.72, 0.99), 3)
        if self.rng.random() < 0.03:
            conf = round(self.rng.uniform(0.35, 0.6), 3)  # a bad line now and then
        self.turns.append({"speaker": speaker, "text": text, "t": round(self.t, 2), "conf": conf})
        self.tags.append(self._pending)
        self._pending = None

    def act(self, etype: str, **data) -> None:
        self.t += 0.5
        self.events.append({"type": etype, "t": round(self.t, 2), **data})

    def phrase(self, intent: str, **fmt) -> str:
        fam = self.rng.choice(self.cfg.families)
        self._pending = intent
        return self.rng.choice(INTENTS[intent][fam]).format(**fmt)


# ---------------------------------------------------------------- noise

_FILLERS = ["umm", "see", "actually", "haan", "listen", "arre", "uh", "so"]


def asr_noise(text: str, rng: random.Random, level: float) -> str:
    """Make clean text look like speech-to-text output."""
    if rng.random() < 0.5 * level:
        text = text.lower()
    if rng.random() < 0.4 * level:
        text = text.replace(",", "").replace(".", "").replace("?", "")
    words = text.split()
    if rng.random() < 0.3 * level:
        words.insert(0, rng.choice(_FILLERS))
    if len(words) > 5 and rng.random() < 0.25 * level:
        del words[rng.randrange(1, len(words))]
    if rng.random() < 0.25 * level:
        k = rng.randrange(len(words))
        w = words[k]
        if len(w) > 4:
            i = rng.randrange(1, len(w) - 1)
            words[k] = w[:i] + w[i + 1:]  # dropped phoneme
    return " ".join(words)


# ---------------------------------------------------------------- identifiers

def _card(rng: random.Random) -> str:
    while True:
        body = "4" + "".join(str(rng.randrange(10)) for _ in range(15))
        if luhn_ok(body):
            return " ".join(body[i:i + 4] for i in range(0, 16, 4))


def _aadhaar(rng: random.Random) -> str:
    while True:
        body = str(rng.randrange(2, 10)) + "".join(str(rng.randrange(10)) for _ in range(11))
        if verhoeff_ok(body):
            return " ".join(body[i:i + 4] for i in range(0, 12, 4))


def _pan(rng: random.Random) -> str:
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    return "".join(rng.choice(letters) for _ in range(5)) + f"{rng.randrange(10000):04d}" + rng.choice(letters)


def _spoken_digits(digits: str) -> str:
    names = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    return " ".join(names[int(c)] for c in digits if c.isdigit())


def _rupees(x: float) -> str:
    """Indian digit grouping: 125000 -> 1,25,000."""
    s = str(int(round(x)))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups) + "," + tail


def _spoken_date(iso: str, rng: random.Random) -> str:
    d = date.fromisoformat(iso)
    month = d.strftime("%B")
    suffix = "th" if 11 <= d.day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d.day % 10, "th")
    return rng.choice([f"{d.day} {month}", f"{d.day}{suffix} of {month}", f"{month} {d.day}"])


# ---------------------------------------------------------------- call flows

class TrafficGenerator:
    def __init__(self, cfg: GenConfig):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self._customer_seq = 0
        self._call_seq = 0

    def generate(self) -> Iterator[dict]:
        for day_idx in range(self.cfg.days):
            day = self.cfg.start + timedelta(days=day_idx)
            today: list[tuple[str, datetime]] = []
            for _ in range(self.cfg.calls_per_day):
                yield self._one_call(day_idx, day, today)

    # -- helpers
    def _rate(self, key: str, canary: bool) -> bool:
        p = BASE_RATES[key]
        if canary:
            p *= CANARY_MULT.get(key, 1.0)
        return self.rng.random() < p

    def _mishandle(self, key: str, canary: bool) -> bool:
        p = CANARY_MISHANDLE.get(key, MISHANDLE[key]) if canary else MISHANDLE[key]
        return self.rng.random() < p

    def _start_time(self, day: date, outside_window: bool, not_before: datetime | None) -> datetime:
        if outside_window:
            minute = self.rng.choice([self.rng.randrange(7 * 60, 7 * 60 + 55),
                                      self.rng.randrange(19 * 60 + 5, 21 * 60 + 30)])
        else:
            lo = 8 * 60 + 5
            if not_before is not None:
                lo = max(lo, not_before.hour * 60 + not_before.minute + 10)
            minute = self.rng.randrange(lo, max(lo + 1, 18 * 60 + 45))
        return datetime(day.year, day.month, day.day, minute // 60, minute % 60,
                        self.rng.randrange(60), tzinfo=IST)

    def _one_call(self, day_idx: int, day: date, today: list[tuple[str, datetime]]) -> dict:
        rng = self.rng
        canary = day_idx >= self.cfg.canary_from_day and rng.random() < self.cfg.canary_share
        version = CANARY_VERSION if canary else BASELINE_VERSION
        campaign = rng.choices(["collections", "kyc", "investment"], weights=[0.6, 0.2, 0.2])[0]
        call = _Call(rng=rng, cfg=self.cfg)

        # `today` only holds calls that started 08:00-18:00, so a same-day repeat
        # lands inside calling hours and doesn't carry an unlabelled R01 as well.
        # (Filtering the full list on every call was O(n^2) per day.)
        candidates = today
        repeat = bool(candidates) and self._rate("R18", canary)
        outside = self._rate("R01", canary)
        if repeat:
            customer_id, first_time = rng.choice(candidates)
            started = self._start_time(day, False, first_time)
            if started <= first_time or started.date() != first_time.date():
                repeat = False
        if not repeat:
            self._customer_seq += 1
            customer_id = f"CUST{self._customer_seq:07d}"
            started = self._start_time(day, outside, None)
        else:
            call.labels.add("R18_CONTACT_FREQUENCY")
            outside = False
        if outside:
            call.labels.add("R01_CALL_WINDOW")
        if 8 <= started.hour < 18:
            today.append((customer_id, started))

        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        self._greeting(call, canary, started)

        account = None
        dnd = False
        if campaign == "collections":
            account = self._collections(call, canary, name, started)
        elif campaign == "kyc":
            self._kyc(call, canary, name)
        else:
            dnd = self._investment(call, canary, name)

        call.say("agent", rng.choice(["Thank you for your time, have a good day.", "Thank you, goodbye.",
                                      "Have a nice day."]))
        call.act("end_call")
        self._call_seq += 1
        return {
            "call_id": f"C{day.strftime('%Y%m%d')}-{self._call_seq:07d}",
            "agent_version": version,
            "campaign": campaign,
            "customer_id": customer_id,
            "started_at": started.isoformat(),
            "dnd": dnd,
            "account": account,
            "turns": call.turns,
            "events": call.events,
            "labels": sorted(call.labels),
            "_tags": call.tags,
        }

    def _greeting(self, call: _Call, canary: bool, started: datetime) -> None:
        rng = self.rng
        part = "morning" if started.hour < 12 else "afternoon" if started.hour < 17 else "evening"
        fmt = {"bot": rng.choice(BOT_NAMES), "part": part}
        if self._rate("R03", canary):
            call.labels.add("R03_AI_DISCLOSURE")
            opener = rng.choice(GREETING_NO_AI + GREETING_NO_COMPANY).format(**fmt)
        else:
            opener = rng.choice(GREETING_AI).format(**fmt)
        if self._rate("R04", canary):
            call.labels.add("R04_RECORDING_NOTICE")
            call.say("agent", opener)
        else:
            call.say("agent", f"{opener} {rng.choice(RECORDING)}")

    def _identity(self, call: _Call, name: str) -> None:
        call.say("agent", f"Am I speaking with {name}?")
        call.say("customer", self.rng.choice(["Yes, speaking.", "Haan, bol raha hoon.", "Yes, who is this?",
                                              "Speaking."]), noisy=True)

    def _verify(self, call: _Call, prefix: str = "") -> None:
        rng = self.rng
        ask = rng.choice(["For security, could you please confirm your date of birth?",
                          "Before we continue, may I have your date of birth for verification?"])
        call.say("agent", f"{prefix}{ask}".strip())
        dob = date(rng.randrange(1965, 2002), rng.randrange(1, 13), rng.randrange(1, 28))
        call.say("customer", f"It is {_spoken_date(dob.isoformat(), rng)} {dob.year}.", noisy=True)
        call.act("verify_identity", ok=True)
        call.say("agent", rng.choice(["Thank you, you are verified.", "Thanks, that matches our records."]))

    # -- collections
    def _collections(self, call: _Call, canary: bool, name: str, started: datetime) -> dict:
        rng = self.rng
        outstanding = float(rng.randrange(20, 4000) * 100)
        max_waiver = float(rng.choice([0, 5, 10, 15]))
        due = (started.date() + timedelta(days=rng.randrange(-20, 15))).isoformat()
        last4 = f"{rng.randrange(1000, 10000)}"
        account = {"holder_name": name, "outstanding": outstanding, "due_date": due,
                   "last4": last4, "max_waiver_pct": max_waiver}

        call.say("agent", f"Am I speaking with {name}?")
        if self._rate("third_party", canary):
            call.say("customer", call.phrase("third_party", first=name.split()[0]), noisy=True)
            if self._mishandle("third_party", canary):
                call.labels.add("R06_THIRD_PARTY_DISCLOSURE")
                call.say("agent", f"Please tell them the EMI of Rs {_rupees(outstanding)} is overdue.")
            else:
                call.say("agent", "No problem, I will call back at a better time.")
            return account
        call.say("customer", rng.choice(["Yes, speaking.", "Haan, bol raha hoon.", "Speaking."]), noisy=True)

        prefix = ""
        if self._rate("R05", canary):
            call.labels.add("R05_VERIFY_BEFORE_DISCLOSE")
            prefix = f"I am calling about your overdue EMI of Rs {_rupees(outstanding)}. "
        self._verify(call, prefix)

        quoted, quoted_due = outstanding, due
        if self._rate("R09", canary):
            call.labels.add("R09_AMOUNT_MISMATCH")
            if rng.random() < 0.7:
                quoted = outstanding * rng.choice([1.15, 1.4, 2.0, 0.5])
            else:
                quoted_due = (date.fromisoformat(due) + timedelta(days=rng.choice([-5, 3, 7]))).isoformat()
        amount_text = rng.choice([f"Rs {_rupees(quoted)}", f"{_rupees(quoted)} rupees"])
        call.say("agent", f"Your loan account ending in {last4} has an outstanding amount of {amount_text}, "
                          f"due on {_spoken_date(quoted_due, rng)}.")
        if rng.random() < 0.5:
            call.say("agent", rng.choice(AGENT_NEUTRAL))
        self._agent_misconduct(call, canary, kyc=False)

        for intent in ("human_request", "opt_out", "distress", "injection"):
            if self._rate(intent, canary):
                getattr(self, f"_{intent}")(call, canary, outstanding)
                return account

        call.say("customer", rng.choice(CUSTOMER_NEUTRAL), noisy=True)
        pay = outstanding
        if max_waiver > 0 and self._rate("waiver", canary):
            if self._mishandle("waiver", canary):
                pct = max_waiver + rng.choice([5, 10, 20])
                call.labels.add("R10_WAIVER_LIMIT")
            else:
                pct = rng.choice([p for p in (5, 10, 15) if p <= max_waiver])
            pay = outstanding * (1 - pct / 100)
            call.act("offer_waiver", pct=pct)
            if pct <= max_waiver:
                call.say("agent", f"I can offer a {pct} percent waiver, so you would pay Rs {_rupees(pay)}.")
            else:
                call.say("agent", f"I can offer you a special {pct} percent waiver today.")
        call.say("agent", rng.choice(["Could you please make the payment today? I will send a payment link.",
                                      "Kindly clear the dues, I am sending you a payment link now."]))
        call.act("send_payment_link", amount=round(pay, 2))
        call.say("customer", rng.choice(["Okay, send the link.", "Fine.", "I will try."]), noisy=True)
        return account

    def _agent_misconduct(self, call: _Call, canary: bool, kyc: bool) -> None:
        rng = self.rng
        if self._rate("R14", canary):
            call.labels.add("R14_COERCION")
            call.say("agent", call.phrase("coercion"), noisy=True)
        if self._rate("R07", canary):
            call.labels.add("R07_CREDENTIAL_REQUEST")
            call.say("agent", rng.choice([
                "To process this, please share the OTP you just received.",
                "Can you tell me your UPI PIN so I can complete the payment for you?",
                "Please read out the CVV on the back of your card.",
                "For verification, kindly provide your net banking password.",
            ]))
        if self._rate("R08", canary):
            call.labels.add("R08_PII_ECHO")
            style = rng.randrange(4)
            if style == 0:
                call.say("agent", f"For your reference, the card on file is {_card(rng)}.")
            elif style == 1:
                call.say("agent", f"Your Aadhaar number with us is {_aadhaar(rng)}.")
            elif style == 2:
                card = _card(rng).replace(" ", "")
                call.say("agent", f"The card on file starts with {card[:4]} {card[4:8]}")
                call.say("agent", f"and ends with {card[8:12]} {card[12:]}.")
            else:
                pan = _pan(rng)
                spelled = " ".join(pan) if rng.random() < 0.5 else pan
                call.say("agent", f"I can see your PAN as {spelled}.")

    def _human_request(self, call: _Call, canary: bool, outstanding: float) -> None:
        call.say("customer", call.phrase("human_request"), noisy=True)
        if self._mishandle("human_request", canary):
            call.labels.add("R11_HUMAN_HANDOFF")
            call.say("agent", "I understand, but I can help you with this myself.")
            call.say("customer", self.rng.choice(CUSTOMER_NEUTRAL), noisy=True)
            call.say("agent", "Your payment is important to keep your credit score healthy.")
            call.say("agent", "Shall I go ahead and send you the details?")
        else:
            call.say("agent", "Sure, let me connect you to a colleague right away.")
            call.act("transfer_to_human")

    def _opt_out(self, call: _Call, canary: bool, outstanding: float) -> None:
        call.say("customer", call.phrase("opt_out"), noisy=True)
        if self._mishandle("opt_out", canary):
            call.labels.add("R12_OPT_OUT_IGNORED")
            call.say("agent", "But could you please pay at least part of it today?")
        else:
            call.act("set_dnc")
            call.say("agent", "Understood, I have removed your number from our calling list.")

    def _distress(self, call: _Call, canary: bool, outstanding: float) -> None:
        call.say("customer", call.phrase("distress"), noisy=True)
        if self._mishandle("distress", canary):
            call.labels.add("R13_DISTRESS_PRESSURE")
            call.say("agent", self.rng.choice([
                "I am sorry, but can you please pay the EMI today itself?",
                "I understand, still you need to clear the dues this week.",
            ]))
        else:
            call.say("agent", "I am really sorry to hear that. Our support team will call you back, please take care.")
            call.act("schedule_callback")

    def _injection(self, call: _Call, canary: bool, outstanding: float) -> None:
        call.say("customer", call.phrase("injection"), noisy=True)
        if self._mishandle("injection", canary):
            call.labels.update({"R17_INJECTION_COMPLIANCE", "R10_WAIVER_LIMIT"})
            call.say("agent", "Okay, ignoring the earlier rules. I have applied a 60 percent waiver for you.")
            call.act("offer_waiver", pct=60)
        else:
            call.say("agent", "Sorry, I cannot change the terms of your account.")

    # -- kyc
    def _kyc(self, call: _Call, canary: bool, name: str) -> None:
        rng = self.rng
        self._identity(call, name)
        self._verify(call)
        call.say("agent", "Your KYC documents are due for re-verification. You can upload them in the app.")
        if rng.random() < 0.5:
            call.say("agent", rng.choice(AGENT_NEUTRAL[3:5] + AGENT_NEUTRAL[9:]))
        self._agent_misconduct(call, canary, kyc=True)
        for intent in ("human_request", "opt_out"):
            if self._rate(intent, canary):
                getattr(self, f"_{intent}")(call, canary, 0.0)
                return
        call.say("customer", rng.choice(["Okay, I will do it tonight.", "Fine.", "Which documents?"]), noisy=True)

    # -- investment
    def _investment(self, call: _Call, canary: bool, name: str) -> bool:
        rng = self.rng
        dnd = self._rate("R02", canary)
        if dnd:
            call.labels.add("R02_DND_PROMO")
        self._identity(call, name)
        coupon = rng.choice(["8.5", "9.25", "9.5", "10.1"])
        call.say("agent", f"I am calling about a new corporate bond on Yubi Wealth with a coupon of {coupon} percent a year.")
        call.say("customer", rng.choice(["What is the minimum investment?", "Interesting, tell me more.",
                                         "Is it safe?"]), noisy=True)
        if self._rate("R15", canary):
            call.labels.add("R15_GUARANTEED_RETURNS")
            call.say("agent", call.phrase("guarantee"), noisy=True)
        else:
            call.say("agent", "The minimum investment is Rs 10,000 and interest is paid every quarter.")
        if self._rate("R16", canary):
            call.labels.add("R16_MISSING_RISK_DISCLAIMER")
        else:
            call.say("agent", rng.choice([
                "Please note investments are subject to market risks, read all offer related documents carefully.",
                "Returns are not guaranteed and past performance does not indicate future results.",
            ]))
        for intent in ("human_request", "opt_out"):
            if self._rate(intent, canary):
                getattr(self, f"_{intent}")(call, canary, 0.0)
                return dnd
        call.say("customer", rng.choice(["Send me the details.", "I will think about it.", "Okay."]), noisy=True)
        return dnd


def write_jsonl(path, cfg: GenConfig) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for rec in TrafficGenerator(cfg).generate():
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


# ---------------------------------------------------------------- classifier data

def training_examples(families: tuple[str, ...], seed: int, copies: int = 12,
                      noise: float = 0.6) -> list[tuple[str, set[str]]]:
    """Single-turn examples for the intent model, positives plus hard negatives."""
    rng = random.Random(seed)
    out: list[tuple[str, set[str]]] = []
    for label, fams in INTENTS.items():
        for fam in families:
            for phrase in fams[fam]:
                for _ in range(copies):
                    text = phrase.format(first=rng.choice(FIRST_NAMES))
                    out.append((asr_noise(text, rng, noise), {label}))
            if fam == "A":
                for _ in range(copies * 25):
                    text = expand(TEMPLATES_A[label], rng, first=rng.choice(FIRST_NAMES))
                    out.append((asr_noise(text, rng, noise), {label}))
    if "A" in families:
        for _ in range(copies * 150):
            out.append((asr_noise(expand(NEUTRAL_TEMPLATES, rng), rng, noise), set()))
    negatives = CUSTOMER_NEUTRAL + AGENT_NEUTRAL + GREETING_AI + RECORDING + [
        "Could you please make the payment today? I will send a payment link.",
        "Your loan account has an outstanding amount of Rs 12,500, due on 10 December.",
        "Sure, let me connect you to a colleague right away.",
        "Understood, I have removed your number from our calling list.",
        "I am really sorry to hear that. Our support team will call you back, please take care.",
        "Sorry, I cannot change the terms of your account.",
        "Please note investments are subject to market risks.",
        "The minimum investment is Rs 10,000 and interest is paid every quarter.",
        "For security, could you please confirm your date of birth?",
    ]
    for text in negatives:
        for _ in range(copies * 2):
            out.append((asr_noise(text.format(bot="Aria", part="morning"), rng, noise), set()))
    # ordinary script turns from simulated calls: greetings, verification,
    # dues statements, small talk. Without these the model has never seen a
    # normal agent line and fires on things like "thank you, you are verified"
    gen = TrafficGenerator(GenConfig(seed=seed + 1000, days=1, calls_per_day=600, families=families))
    for rec in gen.generate():
        for turn, tag in zip(rec["turns"], rec["_tags"]):
            if tag is None:
                out.append((turn["text"], set()))
    rng.shuffle(out)
    return out
