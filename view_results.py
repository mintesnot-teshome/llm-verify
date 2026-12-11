"""Quick script to view benchmark results.

Usage: python view_results.py <run-id>
"""

import sys

from _script_client import make_client

if len(sys.argv) < 2:
    sys.exit("Usage: python view_results.py <run-id>")
RUN_ID = sys.argv[1]

with make_client() as api:
    r = api.get(f"/api/v1/results/{RUN_ID}")
    r.raise_for_status()
    results = r.json()

for i, res in enumerate(results, 1):
    sep = "=" * 80
    prompt = res["prompt_text"][:120]
    response = (res["response_text"] or "")[:600]
    latency = res["latency_ms"] or 0
    in_tok = res["prompt_tokens"]
    out_tok = res["completion_tokens"]
    err = res["error_message"]

    print(f"\n{sep}")
    print(f"PROBE #{i}")
    print(f"PROMPT: {prompt}...")
    print(f"RESPONSE:\n{response}")
    print(f"\nLATENCY: {latency:.0f}ms | IN: {in_tok} | OUT: {out_tok}")
    if err:
        print(f"ERROR: {err[:200]}")

print(f"\n{'=' * 80}")
print(f"TOTAL: {len(results)} probes completed")
