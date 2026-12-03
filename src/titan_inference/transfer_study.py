"""Grouped-holdout workload-transfer study over measured (or simulated) exhaustive grids.

Protocol (predeclared in the study config; see docs/methodology.md § Transfer study)
-------------------------------------------------------------------------------------
1. **Grids.** Every task (workload) in the family has an exhaustive grid study with ``R``
   repetitions per configuration, measured with the base backend (or simulated). Their cost is
   the *prior acquisition cost*, reported separately from online tuning cost.
2. **Replay dataset.** All grid attempts (successes and failures) are exported with provenance.
3. **Reference tables (hidden).** Per task, every configuration's pooled objective and
   feasibility over all its recorded repetitions. The best feasible pooled value is the
   *empirical reference* (not a global optimum). Optimizers never see these tables.
4. **Leave-one-task-out splits.** For each target, the prior contains only the other tasks;
   a leakage check refuses any prior containing the target's id or workload checksum.
5. **Campaigns.** For each target × method × seed, a real TITAN study runs against the replay
   backend with the same budget, the same shared initial-design size and no baseline trial.
   Replay picks one recorded repetition per evaluation (seeded), so campaigns see recorded noise.
6. **Scoring.** A campaign's selection (its best observed feasible configuration) is scored by
   its *reference-table* value: the pooled value over **all** recorded repetitions. That value
   includes the repetition that selected it, so it is not fully independent of the selecting
   observation (a mild winner's-curse bias shared by every method; a held-out-repetition
   sensitivity analysis is in scripts/transfer_extra_comparisons.py). Attempts-to-target is
   right-censored at the budget; the success fraction is always reported next to it; results are
   shown for every target, regressions included; a target with no feasible configuration in its
   grid is reported but excluded from the cross-target means (every method would score 0).
"""

from __future__ import annotations

import copy
import json
import shutil
import statistics
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import svgplot
from .backends.replay import export_replay
from .canonical import atomic_write_json, atomic_write_text, canonical_hash, read_json
from .config import DEFAULT_DESCRIPTOR_FEATURES, WorkloadSection, allowed_roots, load_config, resolve_authorized_path
from .errors import ConfigError, OutputExistsError
from .metrics import aggregate_candidate
from .optimizers.transfer import build_prior
from .provenance import collect as collect_provenance
from .records import RequestRecord
from .searchspace import candidate_id
from .stats import bootstrap_mean_ci, censored_summary, mean
from .storage import StudyStore, utcnow
from .study import Study, summarize_study
from .workload import build_workload, descriptor

METHODS = ("random", "tpe", "transfer_nearest", "transfer_random_sources", "transfer_nearest_guarded")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TaskSpec(_Strict):
    task_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")]
    workload: WorkloadSection
    grid_run: str | None = None


class GridSpec(_Strict):
    repeats: Annotated[int, Field(ge=1, le=10)] = 2
    generate: bool = False


class CampaignSpec(_Strict):
    seeds: list[Annotated[int, Field(ge=0)]] = Field(min_length=1)
    max_trial_attempts: Annotated[int, Field(ge=2)]
    repeats_per_candidate: Annotated[int, Field(ge=1, le=5)] = 1
    n_initial: Annotated[int, Field(ge=0)] = 3


class TransferSettings(_Strict):
    k_sources: Annotated[int, Field(ge=1)] = 1
    configs_per_source: Annotated[int, Field(ge=1)] = 2
    n_warm_start: Annotated[int, Field(ge=1)] = 2
    descriptor_features: list[str] = Field(default_factory=lambda: list(DEFAULT_DESCRIPTOR_FEATURES))
    ood_quantile: Annotated[float, Field(gt=0, le=1)] = 0.95


class TargetDefinition(_Strict):
    fraction_of_reference: Annotated[float, Field(gt=0, le=1)] = 0.95


class TransferStudyConfig(_Strict):
    schema_version: Literal[1]
    name: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")]
    description: str = ""
    base_config: str
    grid: GridSpec = Field(default_factory=GridSpec)
    allow_live_grid_generation: bool = False
    tasks: list[TaskSpec] = Field(min_length=3)
    methods: list[
        Literal["random", "tpe", "transfer_nearest", "transfer_random_sources", "transfer_nearest_guarded"]
    ] = Field(min_length=2)
    campaign: CampaignSpec
    transfer: TransferSettings = Field(default_factory=TransferSettings)
    target: TargetDefinition = Field(default_factory=TargetDefinition)
    bootstrap_resamples: Annotated[int, Field(ge=200)] = 10_000


def _load(path: Path, overrides: list[str]) -> tuple[TransferStudyConfig, dict[str, Any]]:
    from .config import apply_overrides

    doc = apply_overrides(yaml.safe_load(path.read_text(encoding="utf-8")) or {}, overrides)
    try:
        cfg = TransferStudyConfig.model_validate(doc)
    except ValidationError as exc:
        raise ConfigError(
            "transfer-study configuration is invalid",
            details=[f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()],
        ) from exc
    ids = [t.task_id for t in cfg.tasks]
    if len(set(ids)) != len(ids):
        raise ConfigError("task ids must be unique")
    kinds = {t.workload.arrival.process == "closed_loop" for t in cfg.tasks}
    if len(kinds) > 1:
        raise ConfigError("tasks mix open- and closed-loop arrivals; their load descriptors are not comparable")
    return cfg, doc


def _base_document(cfg: TransferStudyConfig) -> dict[str, Any]:
    p = resolve_authorized_path(cfg.base_config, roots=allowed_roots())
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _space_size(base: dict[str, Any]) -> int:
    from pydantic import TypeAdapter

    from .searchspace import ParamSpec, SearchSpace

    adapter: TypeAdapter[Any] = TypeAdapter(ParamSpec)
    size = SearchSpace({k: adapter.validate_python(v) for k, v in base["search_space"].items()}).size()
    if size is None:
        raise ConfigError("transfer studies need a finite search space for exhaustive grids")
    return size


def _grid_document(base: dict[str, Any], task: TaskSpec, cfg: TransferStudyConfig, out_dir: Path) -> dict[str, Any]:
    doc = copy.deepcopy(base)
    doc["study"]["name"] = f"grid-{task.task_id}"[:64]
    doc["workload"] = task.workload.model_dump(mode="json")
    doc.pop("baseline", None)
    size = _space_size(base)
    reps = cfg.grid.repeats
    doc["optimizer"] = {
        "kind": "grid",
        "seed": 0,
        "initial_design": "none",
        "n_initial": 0,
        "repeats_per_candidate": reps,
    }
    attempts = size * reps
    doc["budget"] = {
        "max_trial_attempts": attempts + max(4, attempts // 4),
        "confirmation_attempts_reserved": 0,
        "max_active_study_seconds": float(doc["timeouts"]["trial_seconds"]) * attempts * 3,
        "max_consecutive_failures": attempts + 1,
        "max_retries_per_repetition": 2,
    }
    doc["artifacts"] = {
        "output_directory": str(out_dir),
        "retain_request_records": True,
        "compress_request_records": True,
    }
    return doc


def _campaign_document(
    base: dict[str, Any],
    task: TaskSpec,
    method: str,
    seed: int,
    cfg: TransferStudyConfig,
    replay: Path,
    prior: Path,
    out_dir: Path,
) -> dict[str, Any]:
    doc = copy.deepcopy(base)
    doc["study"]["name"] = f"c-{task.task_id}-{method}-s{seed}"[:64]
    doc["study"]["seed"] = seed
    doc["backend"] = {"kind": "replay", "dataset": str(replay)}
    doc["workload"] = task.workload.model_dump(mode="json")
    doc.pop("baseline", None)
    c = cfg.campaign
    opt: dict[str, Any] = {
        "seed": seed,
        "initial_design": "shared",
        "n_initial": c.n_initial,
        "repeats_per_candidate": c.repeats_per_candidate,
    }
    if method in ("random", "tpe"):
        opt["kind"] = method
    else:
        t = cfg.transfer
        opt["kind"] = "transfer"
        opt["transfer"] = {
            "prior": str(prior),
            "k_sources": t.k_sources,
            "configs_per_source": t.configs_per_source,
            "n_warm_start": t.n_warm_start,
            "descriptor_features": t.descriptor_features,
            "selection": "random_sources" if method == "transfer_random_sources" else "nearest",
            "ood_guard": method == "transfer_nearest_guarded",
            "ood_quantile": t.ood_quantile,
            "then_optimizer": "tpe",
        }
    doc["optimizer"] = opt
    doc["budget"] = {
        "max_trial_attempts": c.max_trial_attempts,
        "confirmation_attempts_reserved": 0,
        "max_active_study_seconds": 1e9,
        "max_consecutive_failures": c.max_trial_attempts,
        "max_retries_per_repetition": 0,
    }
    doc["artifacts"] = {"output_directory": str(out_dir), "retain_request_records": False}
    return doc


def _run_or_resume(doc: dict[str, Any], out_dir: Path, command: str) -> dict[str, Any]:
    if out_dir.exists() and (out_dir / "study.sqlite").is_file():
        store = StudyStore.open(out_dir, readonly=True)
        try:
            if store.get_meta("study_status") == "completed":
                return summarize_study(store)  # finished evidence is read, never re-opened for writing
        finally:
            store.close()
        study = Study.resume(out_dir, command=command)
    else:
        if out_dir.exists():
            shutil.rmtree(out_dir)  # an empty/partial directory with no database holds no evidence
        loaded = load_config(document=doc)
        study = Study.create(loaded, command=command)
    try:
        return study.run()
    finally:
        study.close()


def reference_table(replay_doc: dict[str, Any], task: TaskSpec, base: dict[str, Any], repeats: int) -> dict[str, Any]:
    """Pooled objective/feasibility of every recorded configuration of one task (hidden from optimizers).

    A configuration counts as fully executed when it has ``repeats`` successful repetitions, as in the
    study engine: a transient failure that was retried successfully does not disqualify it, while a
    repetition that never succeeded does.
    """
    loaded = load_config(
        document={**copy.deepcopy(base), "workload": task.workload.model_dump(mode="json"), "baseline": None},
        check_paths=False,
    )
    cfg = loaded.config
    checksum = build_workload(task.workload).checksum
    by_cid: dict[str, dict[str, Any]] = {}
    for o in replay_doc["observations"]:
        if o["workload_checksum"] != checksum or o["phase"] != "search":
            continue
        e = by_cid.setdefault(candidate_id(o["params"]), {"params": o["params"], "ok": [], "failed": 0})
        if o["execution_status"] == "succeeded":
            e["ok"].append([RequestRecord.from_dict(r) for r in o["requests"]])
        else:
            e["failed"] += 1
    table = {}
    for cid, e in sorted(by_cid.items()):
        if e["ok"]:
            agg = aggregate_candidate(
                e["ok"],
                cfg.request_slos,
                cfg.constraints,
                executed_all=len(e["ok"]) >= repeats,
                required_repetitions=repeats,
            )
            obj = agg["pooled"].get(cfg.study.objective)
            feas = agg["feasibility"] == "feasible"
        else:
            obj, feas = None, False
        table[cid] = {
            "params": e["params"],
            "objective": obj,
            "feasible": feas,
            "repetitions": len(e["ok"]),
            "failed_attempts": e["failed"],
        }
    feasible = [v["objective"] for v in table.values() if v["feasible"] and v["objective"] is not None]
    return {
        "task_id": task.task_id,
        "workload_checksum": checksum,
        "objective": cfg.study.objective,
        "configs": table,
        "reference": max(feasible) if feasible else None,
        "reference_kind": "best feasible pooled value in the exhaustive grid (empirical, not a global optimum)",
        "n_feasible": len(feasible),
        "space_size": cfg.space().size(),
    }


def analyse_campaign(run: Path, table: dict[str, Any], fraction: float, budget: int) -> dict[str, Any]:
    store = StudyStore.open(run, readonly=True)
    try:
        trials = store.trials("search")
        atts = store.attempts()
        sources: dict[str, int] = {}
        consumed_by_trial: dict[str, int] = {}
        for a in atts:
            if a["consumed"]:
                consumed_by_trial[a["trial_id"]] = consumed_by_trial.get(a["trial_id"], 0) + 1
        ref = table["reference"]
        cum = 0
        best_obs = None
        best_cid = None
        to_target = None
        first_feasible = None
        trace = []
        for t in trials:
            cum += consumed_by_trial.get(t["trial_id"], 0)
            sources[t["proposal_source"]] = sources.get(t["proposal_source"], 0) + 1
            if (
                t["eligible"]
                and t["objective_value"] is not None
                and (best_obs is None or t["objective_value"] > best_obs)
            ):
                best_obs, best_cid = t["objective_value"], t["candidate_id"]
                if first_feasible is None:
                    first_feasible = cum
            truth = table["configs"].get(best_cid) if best_cid else None
            true_val = truth["objective"] if (truth and truth["feasible"]) else None
            if to_target is None and ref and true_val is not None and true_val >= fraction * ref:
                to_target = cum
            trace.append(
                {
                    "attempts": cum,
                    "candidate": t["candidate_id"],
                    "source": t["proposal_source"],
                    "observed": t["objective_value"],
                    "observed_feasibility": t["feasibility"],
                    "incumbent_true": true_val,
                }
            )
        truth = table["configs"].get(best_cid) if best_cid else None
        final_true = truth["objective"] if (truth and truth["feasible"]) else None
        return {
            "run": str(run),
            "attempts_used": store.consumed_attempts(),
            "selected": best_cid,
            "selected_true_objective": final_true,
            "selected_true_feasible": bool(truth and truth["feasible"]),
            "normalized_final": (final_true / ref) if (final_true is not None and ref) else 0.0,
            "attempts_to_target": to_target,
            "first_feasible_attempts": first_feasible,
            "proposal_sources": sources,
            "trace": trace,
            "budget": budget,
        }
    finally:
        store.close()


def run_transfer_study(
    config_path: Path, *, output: Path, overrides: list[str] | None = None, dry_run: bool = False
) -> dict[str, Any]:
    cfg, doc = _load(config_path, overrides or [])
    base = _base_document(cfg)
    out = resolve_authorized_path(str(output), roots=allowed_roots())
    plan = {
        "name": cfg.name,
        "tasks": [t.task_id for t in cfg.tasks],
        "methods": cfg.methods,
        "seeds": cfg.campaign.seeds,
        "campaigns": len(cfg.tasks) * len(cfg.methods) * len(cfg.campaign.seeds),
        "budget_per_campaign": cfg.campaign.max_trial_attempts,
        "output": str(out),
        "base_backend": base["backend"]["kind"],
    }
    if dry_run:
        return {"dry_run": True, "plan": plan, "text": json.dumps(plan, indent=2)}
    cfg_hash = canonical_hash(doc)
    base_hash = canonical_hash(base)
    manifest_path = out / "transfer_manifest.json"
    if out.exists() and any(out.iterdir()):
        prev = read_json(manifest_path) if manifest_path.is_file() else {}
        if prev.get("config_hash") != cfg_hash:
            raise OutputExistsError(f"{out} exists and is not a resumable run of this transfer-study configuration")
        if prev.get("base_config_hash", base_hash) != base_hash:
            raise OutputExistsError(
                f"{out} was created with a different base configuration ({cfg.base_config}); start a new output"
            )
    out.mkdir(parents=True, exist_ok=True)
    if not manifest_path.is_file():
        atomic_write_json(
            manifest_path,
            {
                "config_hash": cfg_hash,
                "base_config_hash": base_hash,
                "base_config": base,
                "config": doc,
                "created_at": utcnow(),
                "plan": plan,
                "provenance": collect_provenance(),
            },
        )

    # 1. grids --------------------------------------------------------------------------------------
    grid_dirs: dict[str, Path] = {}
    for task in cfg.tasks:
        if task.grid_run:
            grid_dirs[task.task_id] = resolve_authorized_path(task.grid_run, roots=allowed_roots())
            continue
        if not cfg.grid.generate:
            raise ConfigError(f"task {task.task_id} has no grid_run and grid.generate is false")
        if base["backend"]["kind"] not in ("synthetic",) and not cfg.allow_live_grid_generation:
            raise ConfigError(
                "generating grids with a live backend needs allow_live_grid_generation: true "
                "(it launches many real measurements)"
            )
        gdir = out / "grids" / task.task_id
        _run_or_resume(_grid_document(base, task, cfg, gdir), gdir, f"transfer-study grid {task.task_id}")
        grid_dirs[task.task_id] = gdir
    grid_cost = {}
    for tid, gdir in grid_dirs.items():
        s = StudyStore.open(gdir, readonly=True)
        try:
            if s.get_meta("study_status") != "completed":
                raise ConfigError(f"grid study {gdir} is not completed; resume it first")
            grid_cost[tid] = {
                "attempts": s.consumed_attempts(),
                "active_seconds": round(s.closed_sessions_active_seconds(), 3),
                "origin": (s.get_meta("backend_capabilities") or {}).get("measurement_origin"),
                "study_id": s.get_meta("study_id"),
            }
        finally:
            s.close()

    # 2. replay dataset & 3. hidden reference tables ---------------------------------------------------
    replay = out / "replay.json"
    if not replay.is_file():
        export_replay([grid_dirs[t.task_id] for t in cfg.tasks], replay)
    rdoc = read_json(replay)
    tables = {t.task_id: reference_table(rdoc, t, base, cfg.grid.repeats) for t in cfg.tasks}
    atomic_write_json(out / "reference_tables.json", tables)

    # 4. priors and leakage-checked splits -------------------------------------------------------------
    descs = {t.task_id: descriptor(build_workload(t.workload)) for t in cfg.tasks}
    splits = {}
    for target in cfg.tasks:
        sources = [t for t in cfg.tasks if t.task_id != target.task_id]
        prior_tasks = [
            {
                "task_id": s.task_id,
                "workload_id": s.workload.id,
                "workload_checksum": tables[s.task_id]["workload_checksum"],
                "descriptor": descs[s.task_id],
                "observations": [
                    {"params": v["params"], "objective": v["objective"], "feasible": v["feasible"]}
                    for v in tables[s.task_id]["configs"].values()
                ],
            }
            for s in sources
        ]
        prior = build_prior(
            prior_tasks,
            base["study"]["objective"],
            {"built_from": {s.task_id: grid_cost[s.task_id]["study_id"] for s in sources}, "leave_out": target.task_id},
        )
        leak = [
            p["task_id"]
            for p in prior_tasks
            if p["workload_checksum"] == tables[target.task_id]["workload_checksum"]
            or p["workload_id"] == target.workload.id
            or p["task_id"] == target.task_id
        ]
        if leak:
            raise ConfigError(f"leakage: prior for {target.task_id} contains {leak}")
        ppath = out / "priors" / f"{target.task_id}.json"
        atomic_write_json(ppath, prior)
        splits[target.task_id] = {
            "target": target.task_id,
            "sources": [s.task_id for s in sources],
            "target_checksum": tables[target.task_id]["workload_checksum"],
            "leakage_check": "passed: no source shares the target id, workload id or checksum",
            "prior": str(ppath.relative_to(out)),
        }
    atomic_write_json(out / "splits.json", splits)

    # 5. campaigns ---------------------------------------------------------------------------------------
    results: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for target in cfg.tasks:
        for method in cfg.methods:
            for seed in cfg.campaign.seeds:
                cdir = out / "campaigns" / target.task_id / method / f"s{seed}"
                d = _campaign_document(
                    base, target, method, seed, cfg, replay, out / "priors" / f"{target.task_id}.json", cdir
                )
                _run_or_resume(d, cdir, f"transfer-study campaign {target.task_id}/{method}/s{seed}")
                res = analyse_campaign(
                    cdir, tables[target.task_id], cfg.target.fraction_of_reference, cfg.campaign.max_trial_attempts
                )
                results.setdefault(target.task_id, {}).setdefault(method, []).append({"seed": seed, **res})

    # 6. analysis ------------------------------------------------------------------------------------------
    analysis = analyse(cfg, tables, results, grid_cost, splits)
    atomic_write_json(
        out / "transfer_results.json", {"generated_at": utcnow(), "analysis": analysis, "campaigns": results}
    )
    md = render_markdown(cfg, analysis)
    atomic_write_text(out / "transfer_report.md", md)
    atomic_write_text(out / "transfer_report.html", render_html(cfg, analysis))
    return {"output": str(out), "summary": analysis["overall"], "text": md}


def analyse(
    cfg: TransferStudyConfig,
    tables: dict[str, Any],
    results: dict[str, Any],
    grid_cost: dict[str, Any],
    splits: dict[str, Any],
) -> dict[str, Any]:
    budget = cfg.campaign.max_trial_attempts
    per_target: dict[str, Any] = {}
    for tid, by_method in results.items():
        rows = {}
        for method, camps in by_method.items():
            finals = [c["normalized_final"] for c in camps]
            m, lo, hi = bootstrap_mean_ci(finals, n_boot=cfg.bootstrap_resamples, seed=7)
            rows[method] = {
                "campaigns": len(camps),
                "mean_normalized_final": m,
                "ci95": [lo, hi],
                "no_feasible_selection": sum(1 for c in camps if not c["selected_true_feasible"]),
                "attempts_to_target": censored_summary([c["attempts_to_target"] for c in camps], budget),
                "first_feasible": censored_summary([c["first_feasible_attempts"] for c in camps], budget),
                # what actually proposed each configuration (e.g. TPE vs its nearest-unvisited fallback)
                "proposal_sources": _sum_counts([c.get("proposal_sources") or {} for c in camps]),
            }
        comparisons = {}
        for a, b in (
            ("transfer_nearest", "tpe"),
            ("tpe", "random"),
            ("transfer_nearest", "transfer_random_sources"),
            ("transfer_nearest_guarded", "transfer_nearest"),
        ):
            if a in by_method and b in by_method:
                pa = {c["seed"]: c for c in by_method[a]}
                pb = {c["seed"]: c for c in by_method[b]}
                seeds = sorted(set(pa) & set(pb))
                diffs = [pa[s]["normalized_final"] - pb[s]["normalized_final"] for s in seeds]
                tt = [
                    (pa[s]["attempts_to_target"] or budget + 1) - (pb[s]["attempts_to_target"] or budget + 1)
                    for s in seeds
                ]
                md, mlo, mhi = bootstrap_mean_ci(diffs, n_boot=cfg.bootstrap_resamples, seed=11)
                td, tlo, thi = bootstrap_mean_ci(tt, n_boot=cfg.bootstrap_resamples, seed=13)
                comparisons[f"{a}_minus_{b}"] = {
                    "paired_seeds": len(seeds),
                    "normalized_final_diff": md,
                    "normalized_final_diff_ci95": [mlo, mhi],
                    "attempts_to_target_diff_capped": td,
                    "attempts_to_target_diff_ci95": [tlo, thi],
                    "note": "paired by seed; attempts-to-target capped at budget+1 for unsuccessful campaigns",
                }
        per_target[tid] = {
            "reference": tables[tid]["reference"],
            "n_feasible_configs": tables[tid]["n_feasible"],
            "space_size": tables[tid]["space_size"],
            "methods": rows,
            "comparisons": comparisons,
            "split": splits[tid],
        }
    overall: dict[str, Any] = {}
    # a target whose grid has no feasible configuration scores 0 for every method: report it, but keep it
    # out of the cross-target means so it cannot dilute (or flatter) any comparison
    scored = [t for t in per_target if per_target[t]["reference"] is not None]
    for method in cfg.methods:
        vals = [
            per_target[t]["methods"][method]["mean_normalized_final"]
            for t in scored
            if per_target[t]["methods"].get(method)
        ]
        succ = [
            per_target[t]["methods"][method]["attempts_to_target"]["success_fraction"]
            for t in scored
            if per_target[t]["methods"].get(method)
        ]
        capped = [
            statistics.fmean([(c["attempts_to_target"] or budget + 1) for c in results[t][method]])
            for t in scored
            if method in results[t]
        ]
        overall[method] = {
            "equal_weight_mean_normalized_final": mean(vals),
            "mean_success_fraction": mean(succ),
            "equal_weight_mean_attempts_to_target_capped": mean(capped),
        }
    negative = [
        {"target": t, "method": m, "delta": c["normalized_final_diff"]}
        for t, row in per_target.items()
        for m, c in row["comparisons"].items()
        if m.startswith("transfer_nearest_minus_tpe")
        and c["normalized_final_diff"] is not None
        and c["normalized_final_diff"] < -0.01
    ]
    origins = sorted({g["origin"] for g in grid_cost.values()})
    return {
        "per_target": per_target,
        "overall": overall,
        "negative_transfer": negative,
        "prior_acquisition_cost": grid_cost,
        "grid_origins": origins,
        "budget": budget,
        "target_fraction": cfg.target.fraction_of_reference,
        "weighting": "equal weight per target; per-target values are means over seeds",
        "targets_without_feasible_configuration": [t for t in per_target if t not in scored],
    }


def _sum_counts(dicts: list[dict[str, int]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = out.get(k, 0) + int(v)
    return dict(sorted(out.items()))


def _f(v: Any, nd: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def render_markdown(cfg: TransferStudyConfig, a: dict[str, Any]) -> str:
    sim = a["grid_origins"] == ["simulated"]
    lines = [f"# Transfer study — {cfg.name}", ""]
    if sim:
        lines += [
            "> **Synthetic harness validation: grids are SIMULATED. Nothing here is evidence that transfer "
            "works on real systems (gate G2 is not claimed).**",
            "",
        ]
    else:
        lines += [
            f"> Grids measured with origin(s) {a['grid_origins']}; campaigns replay those recorded measurements "
            "(`replayed_measured`). This evaluates search policies over a fixed measured table on this "
            "hardware; it is not new live tuning evidence.",
            "",
        ]
    lines += [
        cfg.description,
        "",
        f"- Tasks: {', '.join(a['per_target'])} (leave-one-task-out; leakage checks passed for every split)",
        f"- Methods: {', '.join(cfg.methods)}; seeds: {cfg.campaign.seeds}; budget {a['budget']} attempts per "
        f"campaign; shared initial design {cfg.campaign.n_initial}; no baseline trial",
        f"- Target: reach {a['target_fraction']:.0%} of the task's empirical reference with a configuration that is "
        "feasible in the reference table; attempts-to-target is right-censored at the budget",
        f"- Weighting: {a['weighting']}",
        "",
        "## Overall (equal weight per target)",
        "",
        "| method | mean normalised final value | mean success fraction | mean attempts-to-target (unsuccessful = budget+1) |",
        "|---|---|---|---|",
    ]
    for m, v in a["overall"].items():
        lines.append(
            f"| {m} | {_f(v['equal_weight_mean_normalized_final'])} | {_f(v['mean_success_fraction'])} | "
            f"{_f(v['equal_weight_mean_attempts_to_target_capped'], 2)} |"
        )
    excluded = a.get("targets_without_feasible_configuration") or []
    if excluded:
        lines += [
            "",
            f"Excluded from the means above (no feasible configuration in the grid): {', '.join(excluded)}.",
        ]
    lines += ["", "## Per target", ""]
    for t, row in a["per_target"].items():
        lines += [
            f"### {t}",
            "",
            f"Empirical reference {_f(row['reference'], 4)} ({row['n_feasible_configs']} feasible of "
            f"{row['space_size']} configurations). Sources: {', '.join(row['split']['sources'])}.",
            "",
            "| method | campaigns | mean normalised final [95% CI] | success | median attempts to target | "
            "no feasible selection |",
            "|---|---|---|---|---|---|",
        ]
        for m, r in row["methods"].items():
            ci = r["ci95"]
            att = r["attempts_to_target"]
            med = att["median_attempts"]
            lines.append(
                f"| {m} | {r['campaigns']} | {_f(r['mean_normalized_final'])} "
                f"[{_f(ci[0])}, {_f(ci[1])}] | {att['successes']}/{att['n']} | "
                f"{med if med is not None else '> budget'} | {r['no_feasible_selection']} |"
            )
        for m, r in row["methods"].items():
            srcs = r.get("proposal_sources") or {}
            if srcs:
                lines.append(f"- proposals by `{m}`: " + ", ".join(f"{k} {v}" for k, v in srcs.items()))
        for name, c in row["comparisons"].items():
            lines.append(
                f"- `{name}`: Δ normalised final {_f(c['normalized_final_diff'])} "
                f"[{_f(c['normalized_final_diff_ci95'][0])}, {_f(c['normalized_final_diff_ci95'][1])}], "
                f"Δ attempts-to-target (capped) {_f(c['attempts_to_target_diff_capped'], 2)} over "
                f"{c['paired_seeds']} paired seeds"
            )
        lines.append("")
    lines += ["## Negative transfer", ""]
    if a["negative_transfer"]:
        for n in a["negative_transfer"]:
            lines.append(f"- {n['target']}: transfer_nearest − tpe = {_f(n['delta'])} (transfer hurt on this target)")
    else:
        lines.append(
            "- No target where nearest-workload transfer lowered the mean normalised final value by more "
            "than 0.01 versus cold-start TPE."
        )
    lines += [
        "",
        "## Costs",
        "",
        "Prior acquisition (exhaustive grids; amortised, **not** charged to online budgets):",
        "",
    ]
    for t, c in a["prior_acquisition_cost"].items():
        lines.append(f"- {t}: {c['attempts']} attempts, {c['active_seconds']} active seconds ({c['origin']})")
    lines += [
        "",
        "## Limitations",
        "",
        "- Few tasks and one model/hardware environment: results describe this task family only.",
        "- Replay draws from a small number of recorded repetitions; it reproduces recorded noise, not fresh "
        "variation.",
        "- Bootstrap intervals resample campaigns (seeds) and assume seeds are exchangeable; "
        "they are descriptive at this sample size.",
        "- The reference is the best feasible value *in the grid*, an empirical reference, not a global optimum.",
        "",
    ]
    return "\n".join(lines)


def render_html(cfg: TransferStudyConfig, a: dict[str, Any]) -> str:
    from html import escape

    targets = list(a["per_target"])
    shown = [m for m in cfg.methods if m in ("random", "tpe", "transfer_nearest", "transfer_random_sources")][:4]
    series = [
        (m, [a["per_target"][t]["methods"].get(m, {}).get("mean_normalized_final") for t in targets]) for m in shown
    ]
    chart = svgplot.grouped_bars(
        targets,
        series,
        title="Selected configuration quality by target",
        subtitle="mean over seeds of reference-table value / empirical reference (1.0 = best feasible in grid)",
        y_label="normalised final value",
        reference=1.0,
    )
    succ = [
        (
            m,
            [
                a["per_target"][t]["methods"].get(m, {}).get("attempts_to_target", {}).get("success_fraction")
                for t in targets
            ],
        )
        for m in shown
    ]
    chart2 = svgplot.grouped_bars(
        targets,
        succ,
        title="Fraction of campaigns reaching the target within budget",
        subtitle=f"target: {a['target_fraction']:.0%} of the empirical reference, feasible in the table",
        y_label="success fraction",
    )
    md = render_markdown(cfg, a)
    body = "".join(
        f"<p>{escape(line)}</p>" if line and not line.startswith(("|", "#")) else "" for line in md.splitlines()
    )
    table = "<pre>" + escape("\n".join(line for line in md.splitlines() if line.startswith(("|", "#")))) + "</pre>"
    return (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Transfer study — {escape(cfg.name)}"
        f"</title><style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:auto;padding:20px;"
        f"line-height:1.5}} pre{{background:#f4f4f4;padding:10px;overflow-x:auto}}</style></head><body>"
        f"<h1>Transfer study — {escape(cfg.name)}</h1><figure>{chart}</figure><figure>{chart2}</figure>"
        f"{body}{table}</body></html>"
    )


__all__ = ["METHODS", "TransferStudyConfig", "analyse_campaign", "reference_table", "run_transfer_study"]
