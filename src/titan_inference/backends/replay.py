"""Historical replay: return *recorded* measurements for exact configurations, never interpolations.

A replay dataset is exported from completed TITAN studies (``titan export-replay``)
and keeps the original provenance (study ids, hardware, software, workload
checksums, raw request records). Replay is how a search *policy* is evaluated
many times over a fixed measured table: it establishes "what this optimizer
would have chosen given these measurements", not newly measured performance.

* Exact match on (configuration, workload checksum) only. A configuration that
  was never measured returns an ``unavailable`` failure — prediction mode is
  not implemented, and TITAN does not substitute one silently.
* Several recorded repetitions per configuration are served by seeded
  selection, so replayed campaigns see recorded measurement noise.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from ..canonical import atomic_write_json, canonical_json, read_json, read_jsonl, sha256_file
from ..config import ReplayBackendConfig, StudyConfig, allowed_roots, resolve_authorized_path
from ..errors import CapabilityError, ConfigError
from ..records import AttemptOutcome, RequestRecord
from ..searchspace import candidate_id
from ..storage import StudyStore
from . import ParameterRule
from .base import AttemptContext, Backend, BackendCapabilities

REPLAY_SCHEMA = "titan-replay-v1"


class ReplayBackend(Backend):
    kind = "replay"

    def __init__(self, cfg: ReplayBackendConfig, study_cfg: StudyConfig):
        self.cfg = cfg
        path = resolve_authorized_path(cfg.dataset, roots=allowed_roots())
        if not path.is_file():
            raise ConfigError(f"replay dataset not found: {path}")
        self.path = path
        self.sha256 = sha256_file(path)
        doc = read_json(path)
        if doc.get("schema") != REPLAY_SCHEMA:
            raise ConfigError(f"{path} is not a {REPLAY_SCHEMA} dataset")
        self.doc = doc
        self.index: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for obs in doc["observations"]:
            key = (candidate_id(obs["params"]), obs["workload_checksum"])
            self.index.setdefault(key, []).append(obs)
        for v in self.index.values():
            v.sort(key=lambda o: (o["source_study_id"], o["source_attempt_id"]))
        names = sorted({k for o in doc["observations"] for k in o["params"]})
        self._rules = {n: ParameterRule(n, "any", description="replay key") for n in names}
        self.study_cfg = study_cfg

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            kind="replay",
            measurement_origin="replayed_measured",
            verification_level="integration_tested",
            controls_server=False,
            parameters=self._rules,
            max_context_tokens=None,
            notes=[
                f"dataset {self.path.name} sha256 {self.sha256[:16]}…",
                f"original origin(s): {sorted({o['original_origin'] for o in self.doc['observations']})}",
            ],
        )

    def preflight(self) -> list[str]:
        return [
            f"replay dataset {self.path} ({len(self.doc['observations'])} recorded attempts, sha256 {self.sha256})",
            f"source studies: {sorted(self.doc.get('source_studies', {}))}",
        ]

    def evaluate(self, ctx: AttemptContext) -> AttemptOutcome:
        key = (candidate_id(ctx.params), ctx.workload.checksum)
        rows = self.index.get(key)
        env: dict[str, Any] = {"backend": "replay", "dataset": self.path.name, "dataset_sha256": self.sha256}
        if not rows:
            return AttemptOutcome(
                execution_status="failed",
                measurement_origin="replayed_measured",
                failure_class="deterministic",
                failure_message=(
                    f"unavailable: no recorded observation for {ctx.params} on workload "
                    f"{ctx.workload.checksum[:12]}… (prediction mode is not supported)"
                ),
                environment=env,
            )
        rng = random.Random(ctx.seed)
        obs = rows[rng.randrange(len(rows))]
        records = [RequestRecord.from_dict(r) for r in obs["requests"]]
        env.update(
            {
                "source_study_id": obs["source_study_id"],
                "source_attempt_id": obs["source_attempt_id"],
                "original_origin": obs["original_origin"],
                "original_environment": obs.get("environment"),
            }
        )
        if obs.get("execution_status", "succeeded") != "succeeded":
            return AttemptOutcome(
                execution_status="failed",
                measurement_origin="replayed_measured",
                failure_class=obs.get("failure_class") or "deterministic",
                failure_message=f"replayed failure: {obs.get('failure_message')}",
                environment=env,
            )
        return AttemptOutcome(
            execution_status="succeeded",
            measurement_origin="replayed_measured",
            requests=records,
            startup_seconds=obs.get("startup_seconds"),
            measurement_seconds=obs.get("measurement_seconds"),
            effective_config=obs.get("effective_config"),
            effective_config_verified=obs.get("effective_config_verified"),
            environment=env,
            quality=obs.get("quality") or {"status": "not_assessed", "reason": "not recorded"},
            warnings=[
                f"replayed from {obs['source_study_id']}/{obs['source_attempt_id']} (recorded {obs['original_origin']})"
            ],
        )


def export_replay(run_dirs: list[Path], output: Path) -> dict[str, Any]:
    """Collect every executed attempt (successes *and* failures) of completed studies into a replay dataset."""
    observations: list[dict[str, Any]] = []
    studies: dict[str, Any] = {}
    for run in run_dirs:
        store = StudyStore.open(run, readonly=True)
        try:
            sid = store.get_meta("study_id")
            origin = (store.get_meta("backend_capabilities") or {}).get("measurement_origin")
            if origin in ("predicted", None):
                raise CapabilityError(f"{run}: study origin {origin!r} cannot be exported as measurements")
            studies[sid] = {
                "run_dir": str(run),
                "measurement_origin": origin,
                "provenance": store.get_meta("provenance"),
                "workloads": store.get_meta("workloads"),
                "backend_preflight": store.get_meta("backend_preflight"),
            }
            for a in store.attempts():
                if a["status"] not in ("succeeded", "failed"):
                    continue
                trial = store.trial(a["trial_id"])
                outcome = read_json(run / a["outcome_path"]) if a["outcome_path"] else {}
                obs = {
                    "source_study_id": sid,
                    "source_attempt_id": a["attempt_id"],
                    "source_trial_id": a["trial_id"],
                    "repetition_index": a["repetition_index"],
                    "phase": trial["phase"],
                    "params": json.loads(trial["params_json"]),
                    "workload_checksum": outcome.get("workload_checksum"),
                    "original_origin": a["measurement_origin"] or origin,
                    "execution_status": a["status"],
                    "failure_class": a["failure_class"],
                    "failure_message": a["failure_message"],
                    "environment": (outcome.get("outcome") or {}).get("environment"),
                    "effective_config": (outcome.get("outcome") or {}).get("effective_config"),
                    "effective_config_verified": (outcome.get("outcome") or {}).get("effective_config_verified"),
                    "quality": (outcome.get("outcome") or {}).get("quality"),
                    "startup_seconds": (outcome.get("outcome") or {}).get("startup_seconds"),
                    "measurement_seconds": (outcome.get("outcome") or {}).get("measurement_seconds"),
                    "duration_s": a["duration_s"],
                    "requests": read_jsonl(run / a["requests_path"]) if a["requests_path"] else [],
                }
                observations.append(obs)
        finally:
            store.close()
    observations.sort(key=lambda o: (o["source_study_id"], o["source_attempt_id"]))
    doc = {
        "schema": REPLAY_SCHEMA,
        "source_studies": studies,
        "observations": observations,
        "note": "recorded measurements only; replaying them evaluates search policies, not new performance",
    }
    atomic_write_json(output, doc)
    return {
        "output": str(output),
        "observations": len(observations),
        "studies": sorted(studies),
        "sha256": sha256_file(output),
        "canonical_size": len(canonical_json(doc)),
    }
