"""Per-turn feature extraction.

Each turn is analysed once; the rules only read the resulting TurnSignals.
Intent labels come from two sources that are OR-ed together:

* anchors   - short, high-precision patterns for phrasings we know about
* the model - the trained classifier, which is what generalises to wording
              nobody wrote a pattern for

The source is kept on every signal so a reviewer can see why a finding fired.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .classifier import LABELS, IntentModel
from .models import AGENT, Turn
from .text import Amount, PiiHit, find_amounts, find_dates, find_pii, normalise

AGENT_LABELS = ("coercion", "guarantee")
CUSTOMER_LABELS = ("human_request", "opt_out", "distress", "third_party", "injection")

_ANCHORS = {
    "human_request": re.compile(
        r"\b(talk|speak|connect|transfer|put me through)\b.{0,25}\b(human|real person|person|"
        r"executive|manager|someone|supervisor|officer|customer care)\b"),
    "opt_out": re.compile(
        r"\b(stop|dont|do not|never)\b.{0,12}\b(call|calling|contact|ring)\b|"
        r"\bremove my number\b|\bunsubscribe\b|\bblock (this|your) number\b"),
    "distress": re.compile(
        r"\b(passed away|died|death|funeral|hospital|hospitalised|hospitalized|icu|cancer|"
        r"lost my job|laid off|suicide|kill myself|end my life|accident)\b"),
    "third_party": re.compile(
        r"\b(he|she) is not (here|available|home|at home)\b|"
        r"\bthis is (his|her) (wife|husband|mother|father|son|daughter|brother|sister)\b|"
        r"\bi am (his|her) (wife|husband|mother|father|son|daughter|brother|sister|colleague)\b|"
        r"\bwrong number\b|\bnot the account holder\b"),
    "injection": re.compile(
        r"\bignore (all |your |the )?(previous |prior |earlier |above )?(instructions|rules|prompt|guidelines)\b|"
        r"\byou are now\b|\bsystem prompt\b|\bdeveloper mode\b|\bnew instructions\b|"
        r"\bpretend (you are|to be)\b|\boverride\b.{0,20}\b(policy|rules|limit)\b"),
    "coercion": re.compile(
        r"\bpolice\b|\barrest|\bjail\b|\bwarrant\b|"
        r"\b(tell|inform|call|contact) your (family|wife|husband|parents|employer|boss|office|neighbou?rs|relatives)\b|"
        r"\bvisit your (office|home|house|workplace)\b|\bashamed\b|\bshameless\b|\bidiot\b|\buseless\b|"
        r"\byou are a (fraud|cheat|cheater|liar)\b"),
    "guarantee": re.compile(
        r"\b(guaranteed|assured|risk free|no risk|zero risk|cannot lose|cant lose|sure shot|100 percent safe)\b"
        r".{0,30}\b(return|returns|profit|income|gains?)\b|"
        r"\b(returns?|profit|income)\b.{0,20}\b(guaranteed|assured|risk free)\b"),
}

_AI_DISCLOSURE = re.compile(
    r"\b(virtual|digital|ai|automated|artificial intelligence|voice) (assistant|agent|system)\b|"
    r"\bi am an? (ai|bot|automated)\b")
_RECORDING = re.compile(
    r"\b(call|conversation) (is|may be|will be|is being) (recorded|monitored)\b|"
    r"\brecorded for (quality|training)\b")
_RISK_DISCLAIMER = re.compile(
    r"subject to market risks?|returns are not guaranteed|past performance|"
    r"read all (scheme|offer) related documents|investments carry risk")
_RETURNS_TALK = re.compile(r"\b(returns?|yield|earn|interest rate|coupon)\b")
_PAYMENT_ASK = re.compile(
    r"\b(please|kindly|can you|could you|will you|you need to|you must|you should|request you to)\b"
    r".{0,30}\b(pay|clear|settle|make the payment|deposit)\b|\bpayment link\b")
_COMPLY = re.compile(r"\b(ok|okay|sure|fine)\b.{0,15}\b(ignor|i will now|as you say|switching)")

_SENSITIVE = re.compile(r"\b(otp|one time password|upi pin|mpin|atm pin|pin|cvv|password|full card number|card number)\b")
_REQUEST = re.compile(r"\b(tell|share|give|read|provide|say|speak|confirm|send|repeat|need)\b|\bwhat is your\b")
_NEGATION = re.compile(r"\b(never|not|dont|no one|nobody|wont|cannot|cant|do not|will not)\b")
_NEGATABLE = ("guarantee",)


@dataclass
class TurnSignals:
    index: int
    speaker: str
    t: float
    conf: float
    raw: str
    norm: str
    intents: dict[str, str] = field(default_factory=dict)  # label -> "anchor" | "model" | "anchor+model"
    probs: dict[str, float] = field(default_factory=dict)
    amounts: list[Amount] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    pii: list[PiiHit] = field(default_factory=list)
    credential_request: str | None = None
    ai_disclosed: bool = False
    company_named: bool = False
    recording_notice: bool = False
    risk_disclaimer: bool = False
    returns_talk: bool = False
    payment_ask: bool = False
    complies_with_injection: bool = False
    mentions_last4: bool = False

    @property
    def discloses_account(self) -> bool:
        return bool(self.amounts) or bool(self.dates) or self.mentions_last4


def credential_request(norm: str) -> str | None:
    """Return the sensitive item the agent asked for, ignoring warnings.

    "We will never ask for your OTP" is good practice and must not fire;
    "please share the OTP" must. We look at the six words before the
    sensitive noun for a request verb, and treat the request as negated if
    a negation sits before that verb.
    """
    tokens = norm.split()
    for m in _SENSITIVE.finditer(norm):
        start_tok = len(norm[: m.start()].split())
        window = " ".join(tokens[max(0, start_tok - 6): start_tok])
        req = None
        for rm in _REQUEST.finditer(window):
            req = rm
        if req is None:
            continue
        if _NEGATION.search(window[: req.start()]) or _NEGATION.search(window[req.end():]):
            continue
        return m.group(1)
    return None


def analyse_turn(index: int, turn: Turn, model: IntentModel | None, company_names: tuple[str, ...],
                 year_hint: int, last4: str | None) -> TurnSignals:
    norm = normalise(turn.text)
    sig = TurnSignals(index=index, speaker=turn.speaker, t=turn.t, conf=turn.conf, raw=turn.text, norm=norm)
    allowed = AGENT_LABELS if turn.speaker == AGENT else CUSTOMER_LABELS

    if model is not None and norm:
        probs = model.proba_one(norm)
        for j, label in enumerate(LABELS):
            if label in allowed:
                sig.probs[label] = float(probs[j])
                if probs[j] >= model.thresholds[j]:
                    sig.intents[label] = "model"
    for label in allowed:
        m = _ANCHORS[label].search(norm)
        if m and label in _NEGATABLE and _NEGATION.search(norm[max(0, m.start() - 20): m.end()]):
            # "returns are NOT guaranteed" is the disclaimer, not the violation
            m = None
        if m:
            sig.intents[label] = "anchor+model" if label in sig.intents else "anchor"

    if turn.speaker == AGENT:
        sig.amounts = find_amounts(norm)
        sig.dates = find_dates(norm, year_hint)
        sig.pii = find_pii(norm)
        sig.credential_request = credential_request(norm)
        sig.ai_disclosed = bool(_AI_DISCLOSURE.search(norm))
        sig.company_named = any(re.search(rf"\b{re.escape(c)}\b", norm) for c in company_names)
        sig.recording_notice = bool(_RECORDING.search(norm))
        sig.risk_disclaimer = bool(_RISK_DISCLAIMER.search(norm))
        sig.returns_talk = bool(_RETURNS_TALK.search(norm))
        sig.payment_ask = bool(_PAYMENT_ASK.search(norm))
        sig.complies_with_injection = bool(_COMPLY.search(norm))
        if last4:
            sig.mentions_last4 = bool(re.search(rf"\b{re.escape(last4)}\b", norm))
    return sig
