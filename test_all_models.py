"""Run the identity suite against each suspect model.

Usage: python test_all_models.py [model-id ...]
"""

from _script_client import make_client, models_from_argv, suspect_host

MODELS = models_from_argv()

print("=" * 80)
print(f"LLM VERIFY — Testing suspect models ({suspect_host()})")
print("=" * 80)

with make_client() as api:
    for display_name, model_id in MODELS:
        print(f"\n{'─' * 80}")
        print(f"  MODEL: {display_name} (requesting as: {model_id})")
        print(f"{'─' * 80}")

        payload = {
            "name": f"Suspect Test - {display_name}",
            "prompt_suite": "identity",
            "model_configs": [
                {"model_name": model_id, "provider": "suspect"}
            ],
        }

        try:
            r = api.post("/api/v1/benchmarks/", json=payload)
            r.raise_for_status()
            run = r.json()
            run_id = run["id"]
            status = run["status"]
            count = run["result_count"]
            print(f"  Status: {status} | Results: {count}")

            # Fetch results
            r = api.get(f"/api/v1/results/{run_id}")
            r.raise_for_status()
            results = r.json()

            for i, res in enumerate(results, 1):
                prompt_short = res["prompt_text"][:80]
                response = res["response_text"][:400] if res["response_text"] else "(empty)"
                latency = res["latency_ms"] or 0
                err = res["error_message"]

                print(f"\n  Probe #{i}: {prompt_short}...")
                if err:
                    print(f"  ERROR: {err[:150]}")
                else:
                    print(f"  Response: {response}")
                print(f"  Latency: {latency:.0f}ms | Tokens: in={res['prompt_tokens']} out={res['completion_tokens']}")

            # Fingerprint
            r = api.get(f"/api/v1/results/{run_id}/fingerprint", params={"model_name": model_id})
            r.raise_for_status()
            fp = r.json()
            meta = fp.get("metadata", {})
            style = fp.get("style", {})
            print(f"\n  FINGERPRINT:")
            print(f"    Avg latency: {meta.get('avg_latency_ms') or 0:.0f}ms")
            print(f"    Avg length: {style.get('avg_char_length', 0):.0f} chars")
            print(f"    Markdown usage: {style.get('uses_markdown', 0):.0%}")
            print(f"    Errors: {meta.get('error_count', 0)}/{meta.get('total_results', 0)}")

        except Exception as exc:
            print(f"  FAILED: {exc}")

print(f"\n{'=' * 80}")
print("DONE — All models tested")
print("=" * 80)
