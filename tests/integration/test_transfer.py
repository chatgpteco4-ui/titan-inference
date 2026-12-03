"""Transfer warm start: leakage refusal, deterministic retrieval, fallbacks, and the grouped-holdout harness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from conftest import write_config
from titan_inference.canonical import atomic_write_json
from titan_inference.config import load_config
from titan_inference.errors import ConfigError, OutputExistsError
from titan_inference.optimizers.base import SuggestContext, shared_initial_design
from titan_inference.optimizers.transfer import TransferWarmStart, build_prior
from titan_inference.transfer_study import run_transfer_study
from titan_inference.workload import build_workload, descriptor

pytestmark = pytest.mark.slow


def prior_task(task_id, wl_id, checksum, desc, obs):
    return {
        "task_id": task_id,
        "workload_id": wl_id,
        "workload_checksum": checksum,
        "descriptor": desc,
        "observations": obs,
    }


def transfer_doc(demo_doc, prior_path, **opts):
    demo_doc["optimizer"] = {
        "kind": "transfer",
        "seed": 3,
        "n_initial": 3,
        "transfer": {
            "prior": str(prior_path),
            "k_sources": 1,
            "configs_per_source": 2,
            "n_warm_start": 2,
            "then_optimizer": "random",
            **opts,
        },
    }
    demo_doc.pop("baseline")
    return demo_doc


def make_prior(project, demo_doc, include_target=False):
    target = load_config(document=demo_doc).config
    tw = build_workload(target.workload)
    near = dict(descriptor(tw))
    far = {k: v + 5.0 for k, v in near.items()}
    tasks = [
        prior_task(
            "near",
            "w-near",
            "x" * 64,
            near,
            [
                {"params": {"batch_cap": 12, "scheduler_window": 5}, "objective": 4.0, "feasible": True},
                {"params": {"batch_cap": 8, "scheduler_window": 7}, "objective": 3.9, "feasible": True},
                {"params": {"batch_cap": 1, "scheduler_window": 1}, "objective": 9.9, "feasible": False},
            ],
        ),
        prior_task(
            "far",
            "w-far",
            "y" * 64,
            far,
            [{"params": {"batch_cap": 2, "scheduler_window": 2}, "objective": 1.0, "feasible": True}],
        ),
    ]
    if include_target:
        tasks.append(prior_task("leak", target.workload.id, tw.checksum, near, []))
    path = project / "prior.json"
    atomic_write_json(path, build_prior(tasks, "request_goodput", {"test": True}))
    return path


def test_prior_containing_the_target_is_refused(project, demo_doc):
    p = make_prior(project, demo_doc, include_target=True)
    cfg = load_config(document=transfer_doc(demo_doc, p)).config
    with pytest.raises(ConfigError, match="leakage"):
        TransferWarmStart(cfg)


def test_nearest_retrieval_is_deterministic_and_scores_never_become_observations(project, demo_doc):
    p = make_prior(project, demo_doc)
    cfg = load_config(document=transfer_doc(demo_doc, p)).config
    opt = TransferWarmStart(cfg)
    space = cfg.space()
    desc = descriptor(build_workload(cfg.workload))
    design = shared_initial_design(space, 3, 3, set())
    ctx = SuggestContext(
        space=space,
        seed=3,
        history=[],
        visited=set(),
        n_suggested=0,
        direction="maximize",
        initial_design=design,
        target_descriptor=desc,
    )
    first = opt.suggest(ctx)
    assert first.source == "transfer_warm_start" and first.params == {"batch_cap": 12, "scheduler_window": 5}
    assert first.meta["source_task"] == "near" and first.meta["source_rank"] == 1
    ctx.visited.add(first.candidate_id)
    second = opt.suggest(ctx)
    assert second.params == {"batch_cap": 8, "scheduler_window": 7}  # infeasible source configs are never reused
    ctx.visited.add(second.candidate_id)
    third = opt.suggest(ctx)
    assert third.source == "initial_design" and third.params == design[0]  # n_initial - n_warm = 1 design point
    assert TransferWarmStart(cfg).plan(desc, 3, space)["warm"] == opt.plan(desc, 3, space)["warm"]


def test_out_of_distribution_guard_falls_back(project, demo_doc):
    p = make_prior(project, demo_doc)
    doc = transfer_doc(demo_doc, p, ood_guard=True, ood_quantile=0.5)
    cfg = load_config(document=doc).config
    opt = TransferWarmStart(cfg)
    far_target = {k: v + 100.0 for k, v in descriptor(build_workload(cfg.workload)).items()}
    plan = opt.plan(far_target, 3, cfg.space())
    assert plan["fallback"] == "out_of_distribution" and plan["warm"] == []


def test_grouped_holdout_harness_end_to_end(project):
    repo = Path(__file__).resolve().parents[2]
    base = yaml.safe_load((repo / "configs" / "transfer" / "synthetic_base.yaml").read_text())
    base["search_space"]["batch_cap"]["values"] = [2, 8, 12]
    base["search_space"]["scheduler_window"] = {"type": "integer", "low": 1, "high": 3}
    write_config(project / "configs" / "base.yaml", base)
    study = yaml.safe_load((repo / "configs" / "transfer" / "synthetic_study.yaml").read_text())
    study["base_config"] = "configs/base.yaml"
    study["tasks"] = study["tasks"][:3]
    for t in study["tasks"]:
        t["workload"]["num_requests"] = 40
    study["methods"] = ["tpe", "transfer_nearest"]
    study["campaign"] = {"seeds": [1, 2], "max_trial_attempts": 4, "n_initial": 2}
    study["bootstrap_resamples"] = 500
    write_config(project / "configs" / "ts.yaml", study)
    res = run_transfer_study(project / "configs" / "ts.yaml", output=project / "runs" / "ts")
    out = project / "runs" / "ts"
    splits = json.loads((out / "splits.json").read_text())
    assert all(target not in s["sources"] for target, s in splits.items())
    tables = json.loads((out / "reference_tables.json").read_text())
    assert all(t["space_size"] == 9 for t in tables.values())
    results = json.loads((out / "transfer_results.json").read_text())
    camps = results["campaigns"]
    assert sum(len(v) for t in camps.values() for v in t.values()) == 3 * 2 * 2
    assert all(c["attempts_used"] <= 4 for t in camps.values() for v in t.values() for c in v)
    assert set(res["summary"]) == {"tpe", "transfer_nearest"}
    assert "SIMULATED" in (out / "transfer_report.md").read_text()
    again = run_transfer_study(project / "configs" / "ts.yaml", output=project / "runs" / "ts")  # resumable
    assert again["summary"] == res["summary"]
    manifest = json.loads((out / "transfer_manifest.json").read_text())
    assert manifest["provenance"]["source_tree_sha256"] and manifest["base_config_hash"]
    # the base configuration (SLOs, constraints, space) is part of the protocol: changing it is refused
    base["request_slos"]["ttft_ms"]["maximum"] = 123.0
    write_config(project / "configs" / "base.yaml", base)
    with pytest.raises(OutputExistsError, match="different base configuration"):
        run_transfer_study(project / "configs" / "ts.yaml", output=project / "runs" / "ts")
