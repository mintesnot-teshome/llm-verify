"""Tests for the installed command-line entry point."""

from pathlib import Path

import pytest

from llm_verify.cli import build_parser, main


def test_cli_help_is_available(capsys) -> None:
    assert main([]) == 0
    output = capsys.readouterr().out
    assert "serve" in output
    assert "check" in output


def test_check_requires_a_model() -> None:
    with pytest.raises(SystemExit) as exc_info:
        build_parser().parse_args(["check", "--base-url", "https://api.example.com/v1"])

    assert exc_info.value.code == 2


def test_check_arguments_are_parsed() -> None:
    args = build_parser().parse_args(
        [
            "check",
            "--base-url",
            "https://api.example.com/v1",
            "--model",
            "model-a",
            "--model",
            "model-b",
            "--api-key-env",
            "RESELLER_KEY",
            "--suite",
            "identity",
            "--samples",
            "3",
            "--stream",
            "--temperature",
            "0",
            "--reference",
            "opus.json",
        ]
    )

    assert args.models == ["model-a", "model-b"]
    assert args.api_key_env == "RESELLER_KEY"
    assert args.suites == ["identity"]
    assert args.samples == 3
    assert args.stream is True
    assert args.temperature == 0.0
    assert args.reference == Path("opus.json")
    assert args.save_reference is None
