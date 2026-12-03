"""Configuration validation: invalid studies fail before any work; valid-but-SLO-violating ones do not."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from titan_inference.config import load_config, protocol_hash
from titan_inference.errors import ConfigError


def load(doc, **kw):
    return load_config(document=doc, **kw)


def errors_of(doc, **kw) -> str:
    with pytest.raises(ConfigError) as exc:
        load(doc, **kw)
    return exc.value.render()


def test_demo_config_is_valid(project, demo_doc):
    lc = load(demo_doc)
    assert lc.config.study.objective == "request_goodput"
    assert lc.config.space().size() == 56


def test_unknown_key_rejected_with_reason(project, demo_doc):
    demo_doc["budget"]["max_trial_atempts"] = 5  # typo
    assert "max_trial_atempts: unknown key" in errors_of(demo_doc)


def test_literal_credential_rejected(project, demo_doc):
    demo_doc["backend"]["api_key"] = "sk-secret"
    msg = errors_of(demo_doc)
    assert "literal credentials are not accepted" in msg and "sk-secret" not in msg


def test_goodput_needs_a_per_request_rule(project, demo_doc):
    demo_doc["request_slos"] = {}
    assert "needs an explicit per-request qualifying rule" in errors_of(demo_doc)


def test_direction_must_match_objective(project, demo_doc):
    demo_doc["study"]["direction"] = "minimize"
    assert "must be optimised with direction 'maximize'" in errors_of(demo_doc)


@pytest.mark.parametrize(
    "space,needle",
    [
        ({}, "search space is empty"),
        ({"batch_cap": {"type": "integer", "low": 8, "high": 2}}, "impossible integer range"),
        ({"batch_cap": {"type": "categorical", "values": [1, 1]}}, "duplicate categorical value"),
        (
            {
                "batch_cap": {"type": "categorical", "values": [1, 2]},
                "scheduler_window": {
                    "type": "integer",
                    "low": 1,
                    "high": 4,
                    "condition": {"parent": "nope", "in": [1]},
                },
            },
            "unknown parameter 'nope'",
        ),
        (
            {
                "batch_cap": {"type": "categorical", "values": [1, 2, 500]},
                "scheduler_window": {"type": "integer", "low": 1, "high": 2},
            },
            "above the backend maximum",
        ),
        (
            {
                "batch_cap": {"type": "categorical", "values": [1, 2]},
                "scheduler_window": {"type": "integer", "low": 1, "high": 2},
                "kv_magic": {"type": "categorical", "values": [1]},
            },
            "no tunable parameter of this name",
        ),
    ],
)
def test_search_space_problems(project, demo_doc, space, needle):
    demo_doc["search_space"] = space
    if not space:
        demo_doc.pop("baseline")
    assert needle in errors_of(demo_doc)


def test_baseline_must_be_legal(project, demo_doc):
    demo_doc["baseline"]["params"] = {"batch_cap": 3, "scheduler_window": 1}
    assert "outside the domain of 'batch_cap'" in errors_of(demo_doc)
    demo_doc["baseline"]["params"] = {"batch_cap": 4}
    assert "missing active parameter 'scheduler_window'" in errors_of(demo_doc)


@pytest.mark.parametrize(
    "budget,needle",
    [
        ({"confirmation_attempts_reserved": 3}, "must be even"),
        ({"confirmation_attempts_reserved": 24}, "leaves no search budget"),
        (
            {"max_trial_attempts": 6, "confirmation_attempts_reserved": 4},
            "cannot evaluate the baseline plus one candidate",
        ),
    ],
)
def test_budget_relationships(project, demo_doc, budget, needle):
    demo_doc["budget"].update(budget)
    assert needle in errors_of(demo_doc)


@pytest.mark.parametrize(
    "timeouts,needle",
    [
        ({"request_seconds": 90}, "request_seconds must not exceed"),
        ({"startup_seconds": 60}, "startup_seconds must be smaller"),
        ({"trial_seconds": 400, "request_seconds": 15}, "not even one attempt fits"),
    ],
)
def test_timeout_interactions(project, demo_doc, timeouts, needle):
    demo_doc["timeouts"].update(timeouts)
    assert needle in errors_of(demo_doc)


def test_context_limit_and_arrival_shape(project, demo_doc):
    demo_doc["backend"]["max_context_tokens"] = 512
    assert "exceed the backend context limit" in errors_of(demo_doc)


def test_quality_changing_parameter_rejected_in_performance_study(project, demo_doc, tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    demo_doc["backend"] = {
        "kind": "llamacpp",
        "server_binary": "llama-server",
        "model_path": str(model),
        "model_source": {"repository": "r", "revision": "v", "license": "apache-2.0"},
    }
    demo_doc["search_space"] = {
        "parallel": {"type": "categorical", "values": [1, 2]},
        "cache_type_k": {"type": "categorical", "values": ["f16", "q8_0"]},
    }
    demo_doc["baseline"] = {"params": {"parallel": 1, "cache_type_k": "f16"}}
    demo_doc["workload"]["mixture"] = None
    demo_doc["workload"]["prompt_tokens"] = {"distribution": "fixed", "value": 64}
    demo_doc["workload"]["output_tokens"] = {"distribution": "fixed", "value": 16}
    assert "quality-changing" in errors_of(demo_doc)


def test_paths_must_stay_inside_authorised_roots(project, demo_doc, tmp_path):
    assert "outside the authorised locations" in errors_of(demo_doc, output_directory="/tmp/../etc/titan-escape")
    outside = tmp_path.parent / "elsewhere"
    link = project / "sneaky"
    os.symlink(outside, link)
    assert "outside the authorised locations" in errors_of(demo_doc, output_directory="sneaky/run")
    lc = load(demo_doc, output_directory="runs/ok")
    assert lc.config.artifacts.output_directory == "runs/ok"


def test_endpoint_needs_explicit_load_authorisation(project, demo_doc):
    demo_doc["backend"] = {
        "kind": "openai_endpoint",
        "base_url": "http://10.1.2.3:8000",
        "model": "m",
        "authorization": {"owner": "self", "authorized_by": "me", "max_request_rate_per_s": 1.0, "max_concurrency": 1},
    }
    demo_doc["search_space"] = {}
    demo_doc.pop("baseline")
    msg = errors_of(demo_doc)
    assert "not loopback" in msg and "exceeds the authorised 1.0/s" in msg


def test_api_key_is_never_sent_in_clear_text_to_a_remote_endpoint(project, demo_doc):
    auth = {
        "owner": "self",
        "authorized_by": "me",
        "max_request_rate_per_s": 5.0,
        "max_concurrency": 4,
        "allow_non_loopback": True,
    }
    demo_doc["search_space"] = {}
    demo_doc.pop("baseline")
    demo_doc["backend"] = {
        "kind": "openai_endpoint",
        "base_url": "http://10.1.2.3:8000",
        "model": "m",
        "api_key_env": "MY_ENDPOINT_KEY",
        "authorization": auth,
    }
    assert "clear text" in errors_of(demo_doc)
    demo_doc["backend"]["base_url"] = "https://10.1.2.3:8443"
    assert "clear text" not in errors_of(demo_doc)
    demo_doc["backend"]["base_url"] = "http://127.0.0.1:8000"  # loopback (e.g. an SSH tunnel) stays allowed
    assert "clear text" not in errors_of(demo_doc)


def test_overrides_precedence_and_protocol_identity(project, demo_doc):
    lc = load(
        demo_doc,
        overrides=["budget.max_trial_attempts=30", "artifacts.output_directory=runs/x"],
        output_directory="runs/y",
    )
    assert lc.config.budget.max_trial_attempts == 30
    assert lc.config.artifacts.output_directory == "runs/y"  # explicit --output beats --set
    a = load(demo_doc, output_directory="runs/a")
    b = load(demo_doc, output_directory="runs/b", overrides=["study.description=other words"])
    c = load(demo_doc, output_directory="runs/a", overrides=["budget.max_trial_attempts=30"])
    assert protocol_hash(a.effective) == protocol_hash(b.effective)  # location/prose are not protocol
    assert protocol_hash(a.effective) != protocol_hash(c.effective)  # budgets are


def test_schema_version_and_invalid_yaml(project, demo_doc, tmp_path):
    demo_doc["schema_version"] = 2
    assert "unsupported schema_version 2" in errors_of(demo_doc)
    bad = tmp_path / "bad.yaml"
    bad.write_text("study: [unclosed")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(bad)


def test_valid_config_whose_baseline_violates_slos_is_accepted(project, demo_doc):
    # Invalid configuration != valid configuration that later violates a performance SLO.
    demo_doc["baseline"]["params"] = {"batch_cap": 1, "scheduler_window": 1}  # hopelessly overloaded, still legal
    assert load(demo_doc).config.baseline.params["batch_cap"] == 1


def test_example_templates_reject_until_configured(project):
    repo = Path(__file__).resolve().parents[2]
    with pytest.raises(ConfigError, match="template"):
        load_config(repo / "configs" / "gpu_smoke.example.yaml", check_paths=False)


def _llama_doc(demo_doc, tmp_path, fixed_args):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    demo_doc["backend"] = {
        "kind": "llamacpp",
        "server_binary": "llama-server",
        "model_path": str(model),
        "model_source": {"repository": "r", "revision": "v", "license": "apache-2.0"},
        "fixed_args": fixed_args,
    }
    demo_doc["search_space"] = {"parallel": {"type": "categorical", "values": [1, 2]}}
    demo_doc["baseline"] = {"params": {"parallel": 1}}
    demo_doc["workload"]["mixture"] = None
    demo_doc["workload"]["prompt_tokens"] = {"distribution": "fixed", "value": 64}
    demo_doc["workload"]["output_tokens"] = {"distribution": "fixed", "value": 16}
    return demo_doc


@pytest.mark.parametrize(
    "fixed_args, rejected",
    [
        (["--api-key", "sk-live-123"], True),  # two-token form (was accepted before the release audit)
        (["--api-key=sk-live-123"], True),
        (["--threads", "1", "--hf-token", "hf_live_123"], True),
        (["--API_KEY", "sk-live-123"], True),
        (["--api-key-file", "/run/secrets/key"], False),  # a path to a key file is the recommended form
        (["--max-num-batched-tokens", "8192"], False),
        (["--tokenizer", "some/tokenizer"], False),
        (["--threads", "1"], False),
    ],
)
def test_literal_credentials_rejected_in_both_argument_forms(project, demo_doc, tmp_path, fixed_args, rejected):
    doc = _llama_doc(demo_doc, tmp_path, fixed_args)
    try:
        load(doc, check_paths=False)
        msg = ""
    except ConfigError as exc:
        msg = exc.render()
    assert ("literal credentials are not accepted" in msg) is rejected, msg
    assert "sk-live-123" not in msg and "hf_live_123" not in msg
