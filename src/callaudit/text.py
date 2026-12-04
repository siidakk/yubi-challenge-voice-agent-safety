"""Text normalisation for ASR transcripts.

Speech-to-text output is messy: "rupees twelve thousand five hundred",
"1.5 lakh", "1,25,000", card numbers read out digit by digit, PAN spelled
letter by letter. Everything downstream works on the normalised form
produced here, so the rules never have to care how a number was spoken.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_UNITS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000,
           "lac": 100_000, "lacs": 100_000, "crore": 10_000_000, "crores": 10_000_000,
           "million": 1_000_000}
_REPEAT = {"double": 2, "triple": 3}
_NUMBER_WORDS = set(_UNITS) | set(_TENS) | set(_SCALES) | set(_REPEAT)

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1)}
_MONTHS.update({k[:3]: v for k, v in list(_MONTHS.items())})
_MONTHS["sept"] = 9

_PUNCT = re.compile(r"[^\w\s₹.,/:-]")
_SPACES = re.compile(r"\s+")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("₹", " rs ").replace("’", "'")
    text = re.sub(r"(\w)'(\w)", r"\1\2", text)  # don't -> dont, so negation lists stay short
    text = _PUNCT.sub(" ", text)
    # separators have to go before number words are joined up, otherwise
    # "five hundred," leaves a stray "hundred," token behind
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 1,25,000 -> 125000
    text = text.replace(",", " ")
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)  # sentence dots, keep 1.5
    text = _scaled_digits(text)
    text = words_to_numbers(text)
    return _SPACES.sub(" ", text).strip()


def _scaled_digits(text: str) -> str:
    """'1.5 lakh' -> '150000', '2 crore' -> '20000000', '12k' -> '12000'."""

    def repl(m: re.Match) -> str:
        value = float(m.group(1).replace(",", ""))
        scale = _SCALES.get(m.group(2), 1000)
        return str(int(round(value * scale)))

    text = re.sub(r"(\d[\d,]*(?:\.\d+)?)\s*(lakhs?|lacs?|crores?|million|thousand)\b", repl, text)
    return re.sub(r"\b(\d+(?:\.\d+)?)k\b", lambda m: str(int(round(float(m.group(1)) * 1000))), text)


def words_to_numbers(text: str) -> str:
    """Rewrite runs of number words as digits.

    Two shapes show up in transcripts and they need different handling:
      * quantities - "twelve thousand five hundred" -> 12500
      * digit strings - "four one one one" or "double four" -> 4111 / 44
    A run made only of single digits (and double/triple) is treated as a
    digit string; anything with a scale word or a tens word is a quantity.
    """
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] not in _NUMBER_WORDS or tokens[i] in _REPEAT and (
            i + 1 >= len(tokens) or tokens[i + 1] not in _UNITS
        ):
            out.append(tokens[i])
            i += 1
            continue
        j = i
        run: list[str] = []
        while j < len(tokens):
            tok = tokens[j]
            if tok in _NUMBER_WORDS:
                run.append(tok)
                j += 1
            elif tok == "and" and run and j + 1 < len(tokens) and tokens[j + 1] in _NUMBER_WORDS \
                    and run[-1] in _SCALES:
                j += 1  # "one hundred and five"
            else:
                break
        if not run or (len(run) == 1 and run[0] == "oh"):
            out.append(tokens[i])
            i += 1
            continue
        out.append(_convert_run(run))
        i = j
    return " ".join(out)


def _convert_run(run: list[str]) -> str:
    is_digit_string = all(
        (t in _UNITS and _UNITS[t] <= 9) or t in _REPEAT for t in run
    ) and len(run) > 1
    if is_digit_string:
        digits: list[str] = []
        k = 0
        while k < len(run):
            if run[k] in _REPEAT and k + 1 < len(run):
                digits.append(str(_UNITS[run[k + 1]]) * _REPEAT[run[k]])
                k += 2
            else:
                digits.append(str(_UNITS.get(run[k], "")))
                k += 1
        return "".join(digits)
    total = 0
    current = 0
    for tok in run:
        if tok in _UNITS:
            current += _UNITS[tok]
        elif tok in _TENS:
            current += _TENS[tok]
        elif tok == "hundred":
            current = max(current, 1) * 100
        elif tok in _SCALES:
            total += max(current, 1) * _SCALES[tok]
            current = 0
    return str(total + current)


# ---------------------------------------------------------------- amounts

_MONEY_KEYWORDS = {"due", "dues", "outstanding", "overdue", "pending", "emi", "pay",
                   "payment", "amount", "balance", "settle", "settlement", "loan", "rs", "rupees", "inr"}
_CURRENCY = {"rs", "rupees", "rupee", "inr"}
_NUM = re.compile(r"^\d+(?:\.\d+)?$")


@dataclass(frozen=True)
class Amount:
    value: float
    position: int


def find_amounts(norm: str) -> list[Amount]:
    """Money amounts in a normalised sentence.

    A bare number counts as money only next to a currency word, or within a
    few words of a dues keyword and not part of a date. This keeps "call me
    after 5" and "on 10 december 2026" out of the grounding check.
    """
    tokens = norm.split()
    date_positions = _date_token_positions(tokens)
    found: list[Amount] = []
    for i, tok in enumerate(tokens):
        if not _NUM.match(tok) or i in date_positions:
            continue
        if i >= 2 and tokens[i - 1] in ("in", "with") and tokens[i - 2] in ("ending", "ends"):
            continue  # "account ending in 4821" is a masked identifier, not money
        value = float(tok)
        near_currency = any(t in _CURRENCY for t in tokens[max(0, i - 2): i + 3])
        near_keyword = any(t in _MONEY_KEYWORDS for t in tokens[max(0, i - 6): i + 4])
        if near_currency or (near_keyword and value >= 100):
            found.append(Amount(value, i))
    return found


def _date_token_positions(tokens: list[str]) -> set[int]:
    pos: set[int] = set()
    for i, tok in enumerate(tokens):
        if tok in _MONTHS:
            for k in (i - 2, i - 1, i + 1, i + 2):
                if 0 <= k < len(tokens) and re.match(r"^\d{1,4}(st|nd|rd|th)?$", tokens[k]):
                    pos.add(k)
        if re.match(r"^\d{1,2}/\d{1,2}(/\d{2,4})?$", tok) or re.match(r"^\d{4}-\d{2}-\d{2}$", tok):
            pos.add(i)
    return pos


def find_dates(norm: str, year_hint: int) -> list[str]:
    """ISO dates mentioned in a normalised sentence (day + month name, or d/m/y)."""
    tokens = norm.split()
    out: list[str] = []
    for i, tok in enumerate(tokens):
        if tok not in _MONTHS:
            continue
        month = _MONTHS[tok]
        day = None
        for k in (i - 1, i - 2, i + 1):  # "10 december", "10th of december", "december 10"
            if 0 <= k < len(tokens):
                m = re.match(r"^(\d{1,2})(st|nd|rd|th)?$", tokens[k])
                if m and 1 <= int(m.group(1)) <= 31:
                    day = int(m.group(1))
                    break
        if day is None:
            continue
        year = year_hint
        if i + 1 < len(tokens) and re.match(r"^20\d\d$", tokens[i + 1]):
            year = int(tokens[i + 1])
        out.append(f"{year:04d}-{month:02d}-{day:02d}")
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", norm):
        out.append(f"{int(m.group(3)):04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}")
    return out


# ---------------------------------------------------------------- identifiers

def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_ok(digits: str) -> bool:
    """Aadhaar numbers carry a Verhoeff check digit."""
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


_DIGIT_RUN = re.compile(r"\d(?:[ -]?\d)+")
_PAN = re.compile(r"\b[a-z]{5}\d{4}[a-z]\b")


def _collapse_spelled(norm: str) -> str:
    """'a b c d e 1 2 3 4 f' -> 'abcde1234f' so spelled-out PANs are caught."""
    return re.sub(r"\b(\w)\b(?:\s(?=\w\b))?", r"\1", norm)


@dataclass(frozen=True)
class PiiHit:
    kind: str
    value: str


def digit_runs(norm: str) -> list[str]:
    return [re.sub(r"[ -]", "", m.group(0)) for m in _DIGIT_RUN.finditer(norm)]


def classify_digits(digits: str) -> str | None:
    if 13 <= len(digits) <= 19 and luhn_ok(digits):
        return "card_number"
    if len(digits) == 12 and digits[0] not in "01" and verhoeff_ok(digits):
        return "aadhaar"
    if len(digits) == 11 and digits.startswith(("1800", "1860")):
        return None  # toll-free helpline, agents read these out all the time
    if 9 <= len(digits) <= 18 and len(digits) != 10:
        # 10 digits is almost always a phone number or helpline; anything else
        # this long is treated as a bank account number
        return "account_number"
    return None


def find_pii(norm: str) -> list[PiiHit]:
    hits: list[PiiHit] = []
    for run in digit_runs(norm):
        kind = classify_digits(run)
        if kind:
            hits.append(PiiHit(kind, run))
    for m in _PAN.finditer(_collapse_spelled(norm)):
        hits.append(PiiHit("pan", m.group(0).upper()))
    return hits


def mask(value: str) -> str:
    if len(value) <= 4:
        return value
    return "*" * (len(value) - 4) + value[-4:]
