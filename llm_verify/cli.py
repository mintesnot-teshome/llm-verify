"""Command-line entry point for LLM Verify."""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

import uvicorn

_CHECK_EPILOG = """\
examples:
  # Check a reseller that speaks the OpenAI format; key read from $RESELLER_KEY
  llm-verify check --base-url https://api.reseller.example/v1 \\
      --model claude-opus-4-20250514 --api-key-env RESELLER_KEY

  # Record a reference from the official API (uses ANTHROPIC_API_KEY)
  llm-verify check --provider anthropic --model claude-opus-4-20250514 \\
      --save-reference opus.json

  # Check the reseller against that reference
  llm-verify check --base-url https://api.reseller.example/v1 \\
      --model claude-opus-4-20250514 --api-key-env RESELLER_KEY --reference opus.json

  # See how many requests a check would send, without sending any
  llm-verify check --base-url https://api.reseller.example/v1 \\
      --model claude-opus-4-20250514 --api-key-env RESELLER_KEY --dry-run

exit codes:
  0  no fraud signals (and the reference, if given, matched)
  1  fraud signals found, or the reference did not match
  2  inconclusive
  3  the check could not be run as asked
"""


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="llm-verify",
        description="Check whether an LLM API serves the model it claims to.",
    )
    subparsers = parser.add_subparsers(dest="command")

    serve = subparsers.add_parser("serve", help="Start the API server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", default=8000, type=int)
    serve.add_argument("--reload", action="store_true")

    check = subparsers.add_parser(
        "check",
        help="Probe an endpoint and print a fraud report, without starting the server",
        epilog=_CHECK_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    check.add_argument(
        "--model",
        action="append",
        required=True,
        dest="models",
        metavar="NAME",
        help="Model name to request; repeat to check several models on one endpoint",
    )
    check.add_argument(
        "--base-url",
        default="",
        metavar="URL",
        help="Endpoint to check. Without it, SUSPECT_API_BASE_URL from .env is used",
    )
    check.add_argument(
        "--provider",
        default="",
        choices=["generic", "suspect", "openai", "anthropic"],
        help="Default: generic with --base-url, otherwise suspect",
    )
    check.add_argument(
        "--protocol",
        default="",
        choices=["openai", "anthropic"],
        help="Request format the endpoint speaks. Default: chosen from the provider",
    )
    check.add_argument(
        "--api-key-env",
        default="",
        metavar="VAR",
        help="Name of the environment variable holding the API key for this endpoint",
    )
    check.add_argument(
        "--suite",
        action="append",
        dest="suites",
        choices=["identity", "capability", "fingerprint"],
        help="Prompt suite to run; repeat for several. Default: all three",
    )
    check.add_argument("--samples", type=int, default=1, help="Times each prompt is sent (1-5)")
    check.add_argument("--stream", action="store_true", help="Measure time to first token")
    check.add_argument("--temperature", type=float, default=None)
    check.add_argument(
        "--reference",
        type=Path,
        metavar="FILE",
        help="Reference file from a trusted run to compare the results against",
    )
    check.add_argument(
        "--save-reference",
        type=Path,
        metavar="FILE",
        help="Write this run's results as a reference file (use on an endpoint you trust)",
    )
    check.add_argument(
        "--source",
        default="",
        help="Note stored in a saved reference saying where its answers came from",
    )
    check.add_argument(
        "--dry-run",
        action="store_true",
        help="Show how many requests the check would send, then stop without sending any",
    )
    check.add_argument("--output", type=Path, metavar="FILE", help="Write the report as JSON")
    check.add_argument("--json", action="store_true", help="Print JSON instead of text")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected command."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        uvicorn.run(
            "llm_verify.main:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0
    if args.command == "check":
        return asyncio.run(_check(args))

    parser.print_help()
    return 0


async def _check(args: argparse.Namespace) -> int:
    """Run the `check` command and return its exit code."""
    # Imported here so `--help` and `serve` do not load the database layer.
    from llm_verify.check import (
        ALL_SUITES,
        EXIT_COULD_NOT_RUN,
        CheckError,
        CheckOptions,
        plan_check,
        render_json,
        render_plan,
        render_text,
        run_check,
    )
    from llm_verify.database import async_session_factory, init_db

    options = CheckOptions(
        models=args.models,
        base_url=args.base_url,
        provider=args.provider,
        protocol=args.protocol,
        api_key_env=args.api_key_env,
        suites=args.suites or list(ALL_SUITES),
        samples=args.samples,
        stream=args.stream,
        temperature=args.temperature,
        reference_path=args.reference,
        save_reference_path=args.save_reference,
        source=args.source,
    )

    if args.dry_run:
        try:
            plan = plan_check(options)
        except CheckError as exc:
            print(f"llm-verify: {exc}", file=sys.stderr)
            return EXIT_COULD_NOT_RUN
        _print(plan.model_dump_json(indent=2) if args.json else render_plan(plan))
        return 0

    await init_db()
    async with async_session_factory() as session:
        try:
            result = await run_check(options, session)
        except CheckError as exc:
            await session.rollback()
            print(f"llm-verify: {exc}", file=sys.stderr)
            return EXIT_COULD_NOT_RUN
        await session.commit()

    document = render_json(result)
    if args.output:
        args.output.write_text(document, encoding="utf-8")
    _print(document if args.json else render_text(result))
    for note in result.notes:
        print(f"llm-verify: {note}", file=sys.stderr)
    if not args.json:
        if result.saved_reference is not None:
            _print(f"\nReference saved to {args.save_reference}")
        if args.output:
            _print(f"Report saved to {args.output}")
    return result.exit_code


def _print(text: str) -> None:
    """Print text, replacing characters the terminal's encoding cannot show."""
    encoding = sys.stdout.encoding or "utf-8"
    print(text.encode(encoding, errors="replace").decode(encoding))


if __name__ == "__main__":
    raise SystemExit(main())
