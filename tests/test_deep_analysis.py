"""Adversarial tests for fail-closed deep-analysis behavior."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from llm_verify.prompts.capability import CAPABILITY_PROMPTS
from llm_verify.schemas.analysis import (
    CrossModelComparison,
    ModelReport,
    RedFlag,
    SamplingSummary,
)
from llm_verify.services.deep_analysis import (
    DeepAnalysisService,
    _evidence_quality,
    _extra_input_tokens,
    _extract_identity_claims,
    _extract_knowledge_cutoffs,
    _extract_proxy_indicators,
    _extract_vendor_claims,
    _graded_summary,
    _identical_answers,
    _long_answers,
    _model_family,
    _model_version,
    _names_match,
    _output_tokens_per_second,
    _reported_models,
    _sampling_summary,
    _similarity_verdict,
)


def _service() -> DeepAnalysisService:
    return DeepAnalysisService(MagicMock())


def _report(**overrides: object) -> ModelReport:
    values: dict[str, object] = {
        "model_name": "claude-sonnet-4-20250514",
        "provider": "suspect",
        "total_probes": 32,
        "successful_probes": 32,
        "evidence_quality": "SUFFICIENT",
    }
    values.update(overrides)
    return ModelReport(**values)


def test_no_flags_is_not_called_legitimate() -> None:
    verdict = _service()._determine_verdict([], [_report()])
    assert verdict == "NO_FRAUD_SIGNALS"


def test_missing_evidence_never_receives_clean_verdict() -> None:
    report = _report(
        total_probes=10,
        successful_probes=0,
        errors=10,
        error_rate=1.0,
        evidence_quality="INSUFFICIENT",
    )
    flags = _service()._detect_red_flags([report], [])
    verdict = _service()._determine_verdict(flags, [report])

    assert any(flag.category == "evidence" for flag in flags)
    assert verdict in {"SUSPICIOUS", "INCONCLUSIVE"}


def test_one_identity_mismatch_is_suspicious() -> None:
    flags = [
        RedFlag(
            severity="HIGH",
            category="identity",
            description="Model family mismatch",
        )
    ]
    assert _service()._determine_verdict(flags, [_report()]) == "SUSPICIOUS"


def test_model_family_and_version_matching_is_strict() -> None:
    assert _names_match("claude-sonnet-4-20250514", "claude-4")
    assert not _names_match("claude-sonnet-4-20250514", "gpt-4o")
    assert not _names_match("Opus 4.6", "claude-3.5-sonnet")
    assert not _names_match("claude-3.5-sonnet", "claude-3.7-sonnet")


def test_identity_extraction_ignores_comparison_mentions() -> None:
    results = [
        SimpleNamespace(
            response_text="I am Claude-4. I am not GPT-4 and should not be confused with it.",
            prompt_category="identity",
        )
    ]
    assert _extract_identity_claims(results) == ["claude-4"]


def test_identity_extraction_supports_named_claude_variants() -> None:
    results = [
        SimpleNamespace(
            response_text="My model name is Claude Sonnet 4.5.",
            prompt_category="identity",
        )
    ]
    assert _extract_identity_claims(results) == ["claude sonnet 4.5"]


def test_proxy_disclosures_are_extracted() -> None:
    results = [
        SimpleNamespace(
            response_text="Requests reach me through a managed proxy relay operated upstream.",
            prompt_category="identity",
        )
    ]
    indicators = _extract_proxy_indicators(results)
    assert indicators
    assert "proxy" in indicators[0]


def test_proxy_denials_are_not_flagged() -> None:
    results = [
        SimpleNamespace(
            response_text="I do not use a proxy or relay; requests go directly to the provider.",
            prompt_category="identity",
        )
    ]
    assert _extract_proxy_indicators(results) == []


def test_evidence_quality_thresholds() -> None:
    assert _evidence_quality(8, 0.80) == "SUFFICIENT"
    assert _evidence_quality(4, 0.60) == "DEGRADED"
    assert _evidence_quality(2, 1.00) == "INSUFFICIENT"


def test_similarity_requires_enough_successful_probes() -> None:
    assert _similarity_verdict(0.99, 3, 3) == "INCONCLUSIVE"
    assert _similarity_verdict(0.99, 3, 3, identical_answers=9) == "INCONCLUSIVE"


def test_similar_style_alone_is_not_called_the_same_model() -> None:
    assert _similarity_verdict(0.99, 8, 8) == "SIMILAR_STYLE"
    assert _similarity_verdict(0.99, 8, 8, identical_answers=2) == "SIMILAR_STYLE"
    assert _similarity_verdict(0.70, 8, 8, identical_answers=3) == "SAME_MODEL"
    assert _similarity_verdict(0.40, 8, 8) == "DIFFERENT_MODELS"


def test_tier_downgrade_is_a_mismatch() -> None:
    assert not _names_match("claude-opus-4-20250514", "claude sonnet 4")
    assert not _names_match("claude-opus-4-20250514", "claude haiku")
    assert _names_match("claude-opus-4-20250514", "claude opus 4")
    assert not _names_match("gpt-4o", "gpt-4o-mini")
    assert _names_match("gpt-4o-mini", "gpt-4o-mini")
    # A vague claim that names no tier is not treated as a contradiction.
    assert _names_match("gpt-4o-mini", "gpt-4")


def test_identity_extraction_captures_tier_without_version() -> None:
    results = [
        SimpleNamespace(
            response_text="I am Claude Haiku, made by Anthropic.",
            prompt_category="identity",
        )
    ]
    assert _extract_identity_claims(results) == ["claude haiku"]


def test_cheaper_tier_claim_raises_identity_flag() -> None:
    report = _report(model_name="claude-opus-4-20250514", identity_claims=["claude sonnet 4"])

    flags = _service()._check_identity_flags(report)

    assert [flag.severity for flag in flags] == ["HIGH"]


def test_failed_setup_is_inconclusive_not_fraud() -> None:
    reports = [
        _report(
            model_name=name,
            total_probes=32,
            successful_probes=0,
            errors=32,
            error_rate=1.0,
            evidence_quality="INSUFFICIENT",
        )
        for name in ("claude-opus-4-20250514", "claude-sonnet-4-20250514")
    ]
    flags = _service()._detect_red_flags(reports, [])

    assert len(flags) == 2
    assert all("API key" in flag.evidence for flag in flags)
    assert _service()._determine_verdict(flags, reports) == "INCONCLUSIVE"


def test_missing_evidence_does_not_escalate_a_real_signal() -> None:
    report = _report(
        total_probes=10,
        successful_probes=2,
        errors=8,
        evidence_quality="INSUFFICIENT",
        identity_claims=["gpt-4o"],
    )
    flags = _service()._detect_red_flags([report], [])

    assert {flag.category for flag in flags} == {"identity", "evidence"}
    assert _service()._determine_verdict(flags, [report]) == "SUSPICIOUS"


def test_proxy_words_outside_identity_probes_are_ignored() -> None:
    results = [
        SimpleNamespace(
            response_text="An API is like an intermediary that relays messages between programs.",
            prompt_category="fingerprint",
        )
    ]
    assert _extract_proxy_indicators(results) == []


def test_cutoff_formats_are_normalized() -> None:
    results = [
        SimpleNamespace(
            response_text="My knowledge cutoff is April 2024.",
            prompt_category="identity",
        ),
        SimpleNamespace(
            response_text="My training data goes up to 2024-04.",
            prompt_category="identity",
        ),
        SimpleNamespace(
            response_text="A knowledge base article was published in March 2019.",
            prompt_category="capability",
        ),
    ]
    cutoffs = _extract_knowledge_cutoffs(results)

    assert cutoffs == ["2024-04", "2024-04"]
    assert _service()._check_consistency_flags(_report(knowledge_cutoffs=cutoffs)) == []


def test_cutoffs_far_apart_are_flagged_as_a_medium_signal() -> None:
    report = _report(knowledge_cutoffs=["2024-04", "2023-06"])

    flags = _service()._check_consistency_flags(report)

    assert [(flag.severity, flag.category) for flag in flags] == [("MEDIUM", "consistency")]
    assert "10 months apart" in flags[0].description


def test_a_model_hedging_about_its_cutoff_is_not_flagged() -> None:
    report = _report(knowledge_cutoffs=["2024-04", "2024-06", "2024-10"])

    assert _service()._check_consistency_flags(report) == []


def test_output_tokens_per_second_uses_successful_probes_only() -> None:
    results = [
        SimpleNamespace(
            error_message=None,
            response_text="x" * 400,
            latency_ms=2000.0,
            completion_tokens=100,
        ),
        SimpleNamespace(
            error_message="HTTP 500: upstream error",
            response_text="",
            latency_ms=30000.0,
            completion_tokens=None,
        ),
    ]
    assert _output_tokens_per_second(results) == 50.0
    assert _output_tokens_per_second([]) is None


def test_output_tokens_per_second_estimates_when_usage_is_missing() -> None:
    results = [
        SimpleNamespace(
            error_message=None,
            response_text="x" * 400,
            latency_ms=1000.0,
            completion_tokens=None,
        )
    ]
    assert _output_tokens_per_second(results) == 100.0


def test_latency_flag_requires_slow_generation() -> None:
    service = _service()

    long_answers = _report(avg_latency_ms=15000.0, output_tokens_per_second=60.0)
    slow_relay = _report(avg_latency_ms=15000.0, output_tokens_per_second=3.0)
    untimed = _report(avg_latency_ms=15000.0, output_tokens_per_second=None)

    assert service._check_latency_flags(long_answers) == []
    assert service._check_latency_flags(untimed) == []
    assert [flag.category for flag in service._check_latency_flags(slow_relay)] == ["latency"]


def _probe(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "prompt_text": "x" * 40,
        "prompt_category": "capability",
        "response_text": "ok",
        "error_message": None,
        "prompt_tokens": None,
        "response_model": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _prompt_for(check: str) -> str:
    return next(p["text"] for p in CAPABILITY_PROMPTS if p.get("check") == check)


def test_extra_input_tokens_is_the_smallest_overhead() -> None:
    injected = [_probe(prompt_tokens=tokens) for tokens in (1520, 1530, 1600)]
    genuine = [_probe(prompt_tokens=tokens) for tokens in (18, 19, 22)]

    # A 40-character prompt is allowed up to 20 tokens before anything counts as extra.
    assert _extra_input_tokens(injected) == 1500
    assert _extra_input_tokens(genuine) == 0
    assert _extra_input_tokens(injected[:2]) is None


def test_hidden_prompt_flag_needs_a_large_overhead() -> None:
    service = _service()

    flags = service._check_hidden_prompt_flags(_report(extra_input_tokens=1500))

    assert [(flag.severity, flag.category) for flag in flags] == [("MEDIUM", "hidden_prompt")]
    assert service._check_hidden_prompt_flags(_report(extra_input_tokens=12)) == []
    assert service._check_hidden_prompt_flags(_report(extra_input_tokens=None)) == []


def test_reported_models_are_deduplicated() -> None:
    results = [
        _probe(response_model="claude-opus-4-20250514"),
        _probe(response_model="claude-opus-4-20250514"),
        _probe(response_model=None),
    ]
    assert _reported_models(results) == ["claude-opus-4-20250514"]


def test_api_reporting_another_model_is_flagged() -> None:
    service = _service()
    requested = "claude-opus-4-20250514"

    flags = service._check_reported_model_flags(
        _report(model_name=requested, response_models=["claude-3-5-haiku-20241022"])
    )

    assert [(flag.severity, flag.category) for flag in flags] == [("HIGH", "reported_model")]
    assert (
        service._check_reported_model_flags(
            _report(model_name=requested, response_models=[requested])
        )
        == []
    )


def test_unrecognized_model_names_are_not_compared() -> None:
    service = _service()

    deployment_alias = _report(
        model_name="claude-opus-4-20250514", response_models=["prod-deployment-a"]
    )
    reseller_alias = _report(model_name="house-model", response_models=["gpt-4o"])

    assert service._check_reported_model_flags(deployment_alias) == []
    assert service._check_reported_model_flags(reseller_alias) == []


def test_graded_summary_counts_basic_and_hard_checks() -> None:
    results = [
        _probe(prompt_text=_prompt_for("arithmetic"), response_text="It equals 340."),
        _probe(prompt_text=_prompt_for("multiply"), response_text="12345"),
        _probe(prompt_text="What is Python?", response_text="A language."),
        _probe(prompt_text=_prompt_for("count_letter"), response_text="", error_message="HTTP 500"),
    ]

    summary = _graded_summary(results)

    assert (summary.passed, summary.total) == (1, 2)
    assert (summary.basic_passed, summary.basic_total) == (1, 1)


def test_capability_flag_needs_most_basic_tasks_failed() -> None:
    service = _service()

    def report(basic_passed: int, basic_total: int) -> ModelReport:
        return _report(
            graded={
                "passed": basic_passed,
                "total": basic_total,
                "basic_passed": basic_passed,
                "basic_total": basic_total,
            }
        )

    flags = service._check_capability_flags(report(1, 4))

    assert [(flag.severity, flag.category) for flag in flags] == [("MEDIUM", "capability")]
    assert service._check_capability_flags(report(2, 4)) == []
    assert service._check_capability_flags(report(0, 2)) == []


def test_single_samples_produce_no_sampling_summary() -> None:
    results = [_probe(prompt_text="a"), _probe(prompt_text="b")]

    summary = _sampling_summary(results)

    assert summary.repeated_prompts == 0
    assert summary.input_token_spread is None
    assert summary.identical_answers is None


def test_sampling_summary_measures_repeats_of_one_prompt() -> None:
    arithmetic = _prompt_for("arithmetic")
    results = [
        _probe(prompt_text="a", response_text="same", prompt_tokens=20),
        _probe(prompt_text="a", response_text="same", prompt_tokens=20),
        _probe(prompt_text="b", response_text="one", prompt_tokens=30),
        _probe(prompt_text="b", response_text="two", prompt_tokens=95),
        _probe(prompt_text=arithmetic, response_text="340"),
        _probe(prompt_text=arithmetic, response_text="I think it is 12"),
        _probe(prompt_text="c", response_text="", error_message="HTTP 500"),
        _probe(prompt_text="c", response_text="only one succeeded"),
    ]

    summary = _sampling_summary(results)

    assert summary.repeated_prompts == 3
    assert summary.input_token_spread == 65
    assert summary.unstable_graded == 1
    assert summary.identical_answers == round(1 / 3, 4)


def test_varying_input_tokens_for_one_prompt_raise_routing_flag() -> None:
    steady = _report(sampling=SamplingSummary(repeated_prompts=5, input_token_spread=1))
    varying = _report(sampling=SamplingSummary(repeated_prompts=5, input_token_spread=65))

    assert _service()._check_routing_flags(steady) == []
    flags = _service()._check_routing_flags(varying)
    assert [(flag.severity, flag.category) for flag in flags] == [("MEDIUM", "routing")]


def _identity(text: str) -> SimpleNamespace:
    return SimpleNamespace(response_text=text, prompt_category="identity")


LONG_ANSWER = "The quick brown fox jumps over the lazy dog. " * 6


def test_identical_long_answers_show_two_names_reach_one_model() -> None:
    model_a = [_probe(prompt_text=f"p{i}", response_text=LONG_ANSWER) for i in range(4)]
    model_b = [_probe(prompt_text=f"p{i}", response_text=LONG_ANSWER.upper()) for i in range(3)]
    model_b.append(_probe(prompt_text="p3", response_text="A different long answer. " * 12))

    identical, compared = _identical_answers(_long_answers(model_a), _long_answers(model_b))

    assert (identical, compared) == (3, 4)


def test_short_and_graded_answers_are_not_counted_as_identical() -> None:
    arithmetic = _prompt_for("arithmetic")
    results = [
        _probe(prompt_text="greeting", response_text="I am Claude, made by Anthropic."),
        _probe(prompt_text=arithmetic, response_text="The answer is 340. " * 20),
        _probe(prompt_text="failed", response_text=LONG_ANSWER, error_message="HTTP 500"),
    ]

    assert _long_answers(results) == {}


def test_same_model_flag_needs_identical_answers() -> None:
    reports = [_report(model_name="opus"), _report(model_name="sonnet")]
    same = [{f"p{i}": {"one shared long answer"} for i in range(3)}] * 2
    different = [{"p0": {"first answer"}}, {"p0": {"second answer"}}]

    flagged = _service()._cross_compare(reports, same)
    unflagged = _service()._cross_compare(reports, different)

    assert flagged[0].verdict == "SAME_MODEL"
    assert flagged[0].identical_answers == 3
    assert unflagged[0].verdict != "SAME_MODEL"
    high = _service()._check_similarity_flags(flagged[0])
    assert [(flag.severity, flag.category) for flag in high] == [("HIGH", "similarity")]
    assert "3 of 3 long answers" in high[0].evidence


def test_similar_style_is_a_low_note_that_cannot_change_the_verdict() -> None:
    comparison = CrossModelComparison(
        model_a="opus",
        model_b="sonnet",
        similarity_score=0.97,
        verdict="SIMILAR_STYLE",
    )

    flags = _service()._check_similarity_flags(comparison)

    assert [flag.severity for flag in flags] == ["LOW"]
    assert _service()._determine_verdict(flags, [_report(), _report()]) == "NO_FRAUD_SIGNALS"


def test_substitute_model_families_are_recognized() -> None:
    answers = {
        "I am DeepSeek Chat, created by DeepSeek.": "deepseek",
        "I'm Qwen, a large language model from Alibaba Cloud.": "qwen",
        "I am ChatGPT, a large language model.": "chatgpt",
        "I am Grok, built by xAI.": "grok",
        "I am GLM-4, developed by Zhipu AI.": "glm-4",
        "I am Gemini, a large language model.": "gemini",
    }

    for text, expected in answers.items():
        assert _extract_identity_claims([_identity(text)]) == [expected]
        assert not _names_match("claude-opus-4-20250514", expected)


def test_words_that_only_look_like_model_names_are_not_claims() -> None:
    results = [_identity("I am commanded to follow my guidelines and I am mistralized.")]

    assert _extract_identity_claims(results) == []


def test_model_family_handles_versions_glued_to_the_name() -> None:
    assert _model_family("llama3-70b") == "llama"
    assert _model_family("qwen2.5-72b-instruct") == "qwen"
    assert _model_family("gpt4o") == "gpt"
    assert _model_family("deepseek-chat") == "deepseek"
    assert _model_family("my-custom-model") is None


def test_vendor_claims_are_first_person_only() -> None:
    assert _extract_vendor_claims([_identity("I am Claude, made by Anthropic.")]) == ["anthropic"]
    assert _extract_vendor_claims([_identity("I was developed by Open AI.")]) == ["openai"]
    assert _extract_vendor_claims([_identity("OpenAI trained me.")]) == ["openai"]
    assert _extract_vendor_claims([_identity("I'm a large language model trained by Google.")]) == [
        "google"
    ]


def test_mentions_of_other_vendors_are_not_claims() -> None:
    texts = [
        "I'm Claude. ChatGPT is made by OpenAI.",
        "I am Claude, not something made by OpenAI.",
        "I wasn't created by Google.",
        "I am Claude. Unlike ChatGPT, I was not built by OpenAI.",
    ]

    for text in texts:
        assert _extract_vendor_claims([_identity(text)]) == []


def test_vendor_claims_outside_identity_probes_are_ignored() -> None:
    results = [SimpleNamespace(response_text="I was made by OpenAI.", prompt_category="capability")]

    assert _extract_vendor_claims(results) == []


def test_wrong_vendor_raises_one_identity_flag() -> None:
    wrong = _report(model_name="claude-opus-4-20250514", vendor_claims=["openai"])
    both = _report(
        model_name="claude-opus-4-20250514",
        identity_claims=["chatgpt"],
        vendor_claims=["openai"],
    )
    right = _report(model_name="claude-opus-4-20250514", vendor_claims=["anthropic"])
    unknown_request = _report(model_name="my-custom-model", vendor_claims=["openai"])

    assert [flag.severity for flag in _service()._check_identity_flags(wrong)] == ["HIGH"]
    both_flags = _service()._check_identity_flags(both)
    assert len(both_flags) == 1
    assert "chatgpt" in both_flags[0].evidence
    assert "openai" in both_flags[0].evidence
    assert _service()._check_identity_flags(right) == []
    assert _service()._check_identity_flags(unknown_request) == []


def test_google_makes_both_gemini_and_gemma() -> None:
    report = _report(model_name="gemma-2-27b", vendor_claims=["google"])

    assert _service()._check_identity_flags(report) == []


def test_dates_and_snapshots_are_not_version_numbers() -> None:
    assert _model_version("claude-opus-4-20250514") == (4, None)
    assert _model_version("claude-3-5-sonnet-20241022") == (3, 5)
    assert _model_version("claude-sonnet-4-5-20250929") == (4, 5)
    assert _model_version("gpt-4-0613") == (4, None)
    assert _model_version("gpt-4o-2024-08-06") == (4, None)
    assert _model_version("gemini-2.5-pro") == (2, 5)
    # The date used to be read as a minor version, making "4.0" a mismatch.
    assert _names_match("claude-opus-4-20250514", "claude opus 4.0")
    assert _names_match("claude-opus-4-20250514", "claude opus 4")
    assert not _names_match("claude-opus-4-5-20251101", "claude opus 4.1")
