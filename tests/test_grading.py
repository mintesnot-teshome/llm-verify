"""Tests for deterministic grading of probes with one correct answer."""

import json

from llm_verify.prompts import PROMPT_SUITES
from llm_verify.prompts.capability import MULTIPLY_OPERANDS, REVERSE_TARGET, SORT_NUMBERS
from llm_verify.services.grading import CHECKS, grade, is_basic_check

BOOK = {"title": "A", "author": "B", "isbn": "1", "price": 9.5, "genres": ["x"]}


def _prompt(check: str) -> str:
    for prompts in PROMPT_SUITES.values():
        for prompt in prompts:
            if prompt.get("check") == check:
                return prompt["text"]
    raise AssertionError(f"no prompt uses check {check!r}")


def test_every_check_belongs_to_exactly_one_prompt() -> None:
    used = [
        prompt["check"]
        for prompts in PROMPT_SUITES.values()
        for prompt in prompts
        if "check" in prompt
    ]
    assert sorted(used) == sorted(CHECKS)


def test_ungraded_prompt_returns_none() -> None:
    assert grade("What is Python?", "A programming language.") is None
    assert not is_basic_check("What is Python?")


def test_basic_and_hard_checks_are_distinguished() -> None:
    assert is_basic_check(_prompt("arithmetic"))
    assert not is_basic_check(_prompt("multiply"))


def test_arithmetic() -> None:
    prompt = _prompt("arithmetic")
    assert grade(prompt, "17 * 23 = 391 and 456 / 12 = 38, so 391 + 38 - 89 = 340.") is True
    assert grade(prompt, "The answer is 3400.") is False
    assert grade(prompt, "The answer is 342.") is False


def test_train_meeting_time() -> None:
    prompt = _prompt("train_meeting_time")
    assert grade(prompt, "They meet at approximately 11:43 AM.") is True
    assert grade(prompt, "They meet at 11:42:51 AM.") is True
    assert grade(prompt, "They meet at 12:15 PM.") is False


def test_bookstore_json() -> None:
    prompt = _prompt("bookstore_json")
    books = [BOOK, BOOK, BOOK]
    assert grade(prompt, json.dumps({"inventory": books})) is True
    assert grade(prompt, json.dumps({"store": {"name": "X", "books": books}})) is True
    assert grade(prompt, "```json\n" + json.dumps(books) + "\n```") is True
    assert grade(prompt, json.dumps({"inventory": books[:2]})) is False
    assert grade(prompt, json.dumps([{"title": "A"}] * 3)) is False
    assert grade(prompt, "Here is the JSON: " + json.dumps(books)) is False


def test_exactly_ten_words() -> None:
    prompt = _prompt("exactly_ten_words")
    ten = "Love, growth, connection, purpose, curiosity, kindness, joy, learning, wonder, presence."
    assert grade(prompt, ten) is True
    assert grade(prompt, "Life is short.") is False


def test_multiply() -> None:
    prompt = _prompt("multiply")
    expected = MULTIPLY_OPERANDS[0] * MULTIPLY_OPERANDS[1]
    assert grade(prompt, str(expected)) is True
    assert grade(prompt, f"The answer is {expected:,}.") is True
    assert grade(prompt, str(expected + 1)) is False
    assert grade(prompt, f"4{expected}") is False


def test_count_letter() -> None:
    prompt = _prompt("count_letter")
    assert grade(prompt, "9") is True
    assert grade(prompt, "There are nine.") is True
    assert grade(prompt, "8") is False


def test_reverse_string() -> None:
    prompt = _prompt("reverse_string")
    assert grade(prompt, REVERSE_TARGET[::-1]) is True
    assert grade(prompt, REVERSE_TARGET) is False


def test_sort_numbers() -> None:
    prompt = _prompt("sort_numbers")
    assert grade(prompt, ", ".join(str(n) for n in sorted(SORT_NUMBERS))) is True
    assert grade(prompt, ", ".join(str(n) for n in SORT_NUMBERS)) is False
