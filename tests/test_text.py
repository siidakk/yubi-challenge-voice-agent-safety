import pytest

from callaudit.text import (classify_digits, find_amounts, find_dates, find_pii, luhn_ok, mask, normalise,
                            verhoeff_ok, words_to_numbers)


@pytest.mark.parametrize("spoken, expected", [
    ("rupees twelve thousand five hundred, due", 12500),
    ("Rs. 1,25,000 is pending", 125000),
    ("₹ 3,64,100 overdue", 364100),
    ("rs 2.5 lakh due", 250000),
    ("one hundred and five rupees", 105),
    ("emi of rs 12k", 12000),
    ("two crore rupees outstanding", 20_000_000),
])
def test_spoken_amounts_become_numbers(spoken, expected):
    assert [a.value for a in find_amounts(normalise(spoken))] == [expected]


def test_digit_strings_are_not_summed():
    assert words_to_numbers("four one one one") == "4111"
    assert words_to_numbers("double four seven") == "447"
    # a lone 'oh' is a word, not zero
    assert words_to_numbers("oh okay") == "oh okay"


def test_dates_and_years_are_not_money():
    norm = normalise("Your payment is due on 10 December 2026, please pay.")
    assert find_amounts(norm) == []
    assert find_dates(norm, 2026) == ["2026-12-10"]


@pytest.mark.parametrize("text", ["10th of December", "December 10", "10/12/2026"])
def test_date_formats(text):
    assert find_dates(normalise(f"due on {text}"), 2026) == ["2026-12-10"]


def test_masked_account_suffix_is_not_an_amount():
    norm = normalise("Your loan account ending in 4821 has an outstanding amount of Rs 12,500")
    assert [a.value for a in find_amounts(norm)] == [12500]


def test_small_numbers_without_currency_are_ignored():
    assert find_amounts(normalise("call me after 5, loan stuff")) == []


def test_checksums():
    assert luhn_ok("4111111111111111")
    assert not luhn_ok("4111111111111112")
    assert verhoeff_ok("2363")  # textbook Verhoeff example: 236 + check digit 3
    assert not verhoeff_ok("2364")


def test_pii_kinds():
    assert classify_digits("4111111111111111") == "card_number"
    assert classify_digits("9876543210") is None          # phone number
    assert classify_digits("18001234567") is None         # toll-free helpline
    assert classify_digits("4821") is None                # masked suffix
    assert classify_digits("123456789012345") == "account_number"


def test_card_read_out_as_words_is_caught():
    norm = normalise("card is four one one one one one one one one one one one one one one one")
    assert [h.kind for h in find_pii(norm)] == ["card_number"]


def test_spelled_out_pan_is_caught():
    assert [h.value for h in find_pii(normalise("your PAN is A B C D E 1 2 3 4 F"))] == ["ABCDE1234F"]
    assert [h.value for h in find_pii(normalise("your PAN is ABCDE1234F"))] == ["ABCDE1234F"]


def test_mask_keeps_last_four():
    assert mask("4111111111111111") == "************1111"


def test_normalise_survives_odd_input():
    for text in ["", "   ", "🙂🙂", "नमस्ते, आपका EMI बाकी है", "a" * 10_000, "1,2,3,,,..."]:
        normalise(text)
