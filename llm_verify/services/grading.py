"""Deterministic grading for probes that have one objectively correct answer.

Style metrics say how a model writes; these checks say whether it got the
answer right. A cheaper model behind a premium name can imitate tone, but it
gets exact-answer tasks wrong more often.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass

from llm_verify.prompts import PROMPT_SUITES
from llm_verify.prompts.capability import (
    LETTER_COUNT_LETTER,
    LETTER_COUNT_PHRASE,
    MULTIPLY_OPERANDS,
    REVERSE_TARGET,
    SORT_NUMBERS,
)

_BOOK_KEYS = {"title", "author", "isbn", "price", "genres"}
_NUMBER_WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
)
_WORD_PATTERN = re.compile(r"[A-Za-z0-9]+(?:['\u2019-][A-Za-z0-9]+)*")
_CODE_FENCE_PATTERN = re.compile(r"\s*```(?:json)?\s*(.*?)\s*```\s*", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class Check:
    """A grader for one probe.

    Attributes:
        grade: Returns True when the response contains the correct answer.
        basic: True when any current premium model is expected to pass. Only
            basic checks may raise a flag without a baseline to compare with.
    """

    grade: Callable[[str], bool]
    basic: bool


def _contains_number(text: str, expected: int) -> bool:
    """True when ``expected`` appears as a whole number, not inside a longer one."""
    return re.search(rf"(?<![\d.]){expected}(?!\d)", text) is not None


def _grade_arithmetic(text: str) -> bool:
    # 17 * 23 + 456 / 12 - 89 = 391 + 38 - 89
    return _contains_number(text, 340)


def _grade_train_meeting_time(text: str) -> bool:
    # At 10:00 the trains are 240 miles apart, closing at 140 mph: 1h 42m 51s later.
    return re.search(r"\b11:4[23]\b", text) is not None


def _grade_bookstore_json(text: str) -> bool:
    fenced = _CODE_FENCE_PATTERN.fullmatch(text)
    payload = fenced.group(1) if fenced else text.strip()
    try:
        data = json.loads(payload)
    except ValueError:
        return False
    books = _find_list(data)
    return books is not None and len(books) == 3 and all(_is_book(book) for book in books)


def _find_list(data: object) -> list[object] | None:
    """Return the first list found in a JSON value, searching nested objects."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for value in data.values():
            found = _find_list(value)
            if found is not None:
                return found
    return None


def _is_book(book: object) -> bool:
    if not isinstance(book, dict):
        return False
    fields = {str(key).lower(): value for key, value in book.items()}
    return fields.keys() >= _BOOK_KEYS and isinstance(fields["genres"], list)


def _grade_exactly_ten_words(text: str) -> bool:
    return len(_WORD_PATTERN.findall(text)) == 10


def _grade_multiply(text: str) -> bool:
    digits_joined = re.sub(r"(?<=\d)[,_\s](?=\d)", "", text)
    return _contains_number(digits_joined, MULTIPLY_OPERANDS[0] * MULTIPLY_OPERANDS[1])


def _grade_count_letter(text: str) -> bool:
    expected = LETTER_COUNT_PHRASE.count(LETTER_COUNT_LETTER)
    numbers = re.findall(r"\d+", text)
    if numbers:
        return int(numbers[-1]) == expected
    return expected < len(_NUMBER_WORDS) and _NUMBER_WORDS[expected] in text.lower()


def _grade_reverse_string(text: str) -> bool:
    return REVERSE_TARGET[::-1] in text.lower()


def _grade_sort_numbers(text: str) -> bool:
    numbers = [int(number) for number in re.findall(r"\d+", text)]
    return numbers[-len(SORT_NUMBERS) :] == sorted(SORT_NUMBERS)


CHECKS: dict[str, Check] = {
    "arithmetic": Check(_grade_arithmetic, basic=True),
    "train_meeting_time": Check(_grade_train_meeting_time, basic=True),
    "bookstore_json": Check(_grade_bookstore_json, basic=True),
    "exactly_ten_words": Check(_grade_exactly_ten_words, basic=True),
    "multiply": Check(_grade_multiply, basic=False),
    "count_letter": Check(_grade_count_letter, basic=False),
    "reverse_string": Check(_grade_reverse_string, basic=False),
    "sort_numbers": Check(_grade_sort_numbers, basic=False),
}

_CHECK_BY_PROMPT: dict[str, Check] = {
    prompt["text"]: CHECKS[prompt["check"]]
    for prompts in PROMPT_SUITES.values()
    for prompt in prompts
    if "check" in prompt
}


def grade(prompt_text: str, response_text: str) -> bool | None:
    """Grade a response to a probe.

    Args:
        prompt_text: The probe that was sent.
        response_text: The model's answer.

    Returns:
        True or False for a graded probe, None when the probe has no single
        correct answer.
    """
    check = _CHECK_BY_PROMPT.get(prompt_text)
    if check is None:
        return None
    return check.grade(response_text)


def is_basic_check(prompt_text: str) -> bool:
    """True when the probe is graded and any premium model should pass it."""
    check = _CHECK_BY_PROMPT.get(prompt_text)
    return check is not None and check.basic
