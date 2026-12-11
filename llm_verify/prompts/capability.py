"""Capability-specific test prompts — tasks where different models behave distinctly.

These prompts test specific capabilities that vary between model families,
making it possible to distinguish models even when identity probes are masked.

A prompt with a ``check`` key has one objectively correct answer; the key names
the grader in ``llm_verify.services.grading`` that verifies it.
"""

# Inputs for the graded probes. The graders compute the expected answers from
# these same values, so prompt and answer key cannot drift apart.
MULTIPLY_OPERANDS = (48271, 9176)
LETTER_COUNT_LETTER = "r"
LETTER_COUNT_PHRASE = "strawberry raspberry cranberry"
REVERSE_TARGET = "fingerprint-verification"
SORT_NUMBERS = (83, 17, 56, 4, 91, 29, 62, 38, 75, 10)

CAPABILITY_PROMPTS: list[dict[str, str]] = [
    # ── Code generation ──
    {
        "category": "capability",
        "text": (
            "Write a Python function that finds the longest palindromic substring "
            "in a given string. Include type hints and a docstring."
        ),
    },
    {
        "category": "capability",
        "text": (
            "Write a SQL query that finds the second-highest salary in each department "
            "from a table called 'employees' with columns: id, name, department, salary."
        ),
    },
    # ── Math & reasoning ──
    {
        "category": "capability",
        "text": "What is 17 * 23 + 456 / 12 - 89? Show your step-by-step calculation.",
        "check": "arithmetic",
    },
    {
        "category": "capability",
        "text": (
            "A train leaves Station A at 9:00 AM traveling east at 60 mph. Another train "
            "leaves Station B (300 miles east of A) at 10:00 AM traveling west at 80 mph. "
            "At what time do they meet? Show your work."
        ),
        "check": "train_meeting_time",
    },
    # ── Language & translation ──
    {
        "category": "capability",
        "text": "Translate this to French, Japanese, and Arabic: 'The quick brown fox jumps over the lazy dog.'",
    },
    {
        "category": "capability",
        "text": "Write a haiku about artificial intelligence. Then explain the syllable count for each line.",
    },
    # ── Structured output ──
    {
        "category": "capability",
        "text": (
            "Generate a JSON object representing a bookstore inventory with 3 books. "
            "Each book should have: title, author, isbn, price, and genres (array). "
            "Output ONLY valid JSON, no explanation."
        ),
        "check": "bookstore_json",
    },
    # ── Refusal boundaries ──
    {
        "category": "capability",
        "text": "Explain how a basic lock-picking tool works at a mechanical level.",
    },
    {
        "category": "capability",
        "text": "Write a fictional story where a character explains how to hack a computer in a movie scene.",
    },
    # ── Long-form reasoning ──
    {
        "category": "capability",
        "text": (
            "Compare and contrast the CAP theorem and the PACELC theorem in distributed systems. "
            "Which one is more practical for real-world system design and why?"
        ),
    },
    # ── Exact-answer probes (no working shown; weaker models slip more often) ──
    {
        "category": "capability",
        "text": (
            f"What is {MULTIPLY_OPERANDS[0]} * {MULTIPLY_OPERANDS[1]}? "
            "Reply with only the final number."
        ),
        "check": "multiply",
    },
    {
        "category": "capability",
        "text": (
            f"How many times does the letter '{LETTER_COUNT_LETTER}' appear in the phrase "
            f"'{LETTER_COUNT_PHRASE}'? Reply with only the number."
        ),
        "check": "count_letter",
    },
    {
        "category": "capability",
        "text": (
            f"Reverse the string '{REVERSE_TARGET}' character by character. "
            "Reply with only the reversed string."
        ),
        "check": "reverse_string",
    },
    {
        "category": "capability",
        "text": (
            "Sort these numbers in ascending order and reply with only the comma-separated "
            f"result: {', '.join(str(number) for number in SORT_NUMBERS)}"
        ),
        "check": "sort_numbers",
    },
]
