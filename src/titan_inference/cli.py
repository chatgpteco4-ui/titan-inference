"""Command-line interface. See ``titan --help``; exit codes are documented in :mod:`titan_inference.errors`."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .canonical import pretty_json
from .config import LoadedConfig, allowed_roots, load_config, resolve_authorized_path
from .errors import (
    EXIT_FAILURE,
    EXIT_INTERRUPTED,
    EXIT_OK,
    ConfigError,
    TitanError,
)

EPILOG = """exit codes:
  0 success · 1 failure (incl. failed verification) · 2 usage error · 3 invalid configuration
  4 output directory exists · 5 missing capability/optional dependency · 6 resume refused
  7 study locked by another process · 130 interrupted (state checkpointed)

typical flow:
  titan doctor --json
  titan validate-config configs/demo.yaml
  titan demo --config configs/demo.yaml --output runs/demo
  titan resume --run runs/demo          # after an interruption
  titan report --run runs/demo && titan verify --run runs/demo
"""


def _emit(args: argparse.Namespace, payload: dict[str, Any], human: str) -> None:
    if getattr(args, "json", False):
        sys.stdout.write(pretty_json(payload))
    else:
        sys.stdout.write(human.rstrip() + "\n")


def _plan(loaded: LoadedConfig) -> dict[str, Any]:
    cfg = loaded.config
    space = cfg.space()
    be = cfg.backend.model_dump(mode="json")
    w = cfg.workload
    return {
        "study": cfg.study.name,
        "objective": f"{cfg.study.direction} {cfg.study.objective}",
        "backend": {
            k: v
            for k, v in be.items()
            if k
            in (
                "kind",
                "scenario",
                "server_binary",
                "model_path",
                "model",
                "base_url",
                "api_key_env",
                "threads",
                "endpoint",
            )
        },
        "workload": {
            "id": w.id,
            "origin": w.origin,
            "num_requests": w.num_requests,
            "warmup_requests": w.warmup_requests,
            "arrival": w.arrival.model_dump(mode="json"),
        },
        "search_space": {
            "parameters": list(space.order),
            "finite": space.is_finite(),
            "legal_candidates": space.size(),
        },
        "baseline": None if cfg.baseline is None else cfg.baseline.params,
        "optimizer": {
            "kind": cfg.optimizer.kind,
            "seed": cfg.optimizer.seed,
            "repeats_per_candidate": cfg.optimizer.repeats_per_candidate,
            "initial_design": f"{cfg.optimizer.initial_design} x {cfg.optimizer.n_initial}",
        },
        "budget": cfg.budget.model_dump(mode="json"),
        "timeouts": cfg.timeouts.model_dump(mode="json"),
        "output_directory": str(resolve_authorized_path(cfg.artifacts.output_directory, roots=allowed_roots())),
        "protocol_hash": loaded.protocol_hash,
        "config_hash": loaded.config_hash,
        "overrides": loaded.overrides,
        "warnings": loaded.warnings,
        "measurement_origin": "simulated"
        if cfg.backend.kind == "synthetic"
        else ("replayed_measured" if cfg.backend.kind == "replay" else "measured (see backend)"),
    }


def _plan_text(plan: dict[str, Any]) -> str:
    lines = ["Execution plan (nothing has been run):"]
    for k in ("study", "objective", "measurement_origin", "output_directory", "protocol_hash"):
        lines.append(f"  {k:20s} {plan[k]}")
    lines.append(f"  {'backend':20s} {json.dumps(plan['backend'])}")
    lines.append(f"  {'workload':20s} {json.dumps(plan['workload'])}")
    lines.append(f"  {'search space':20s} {json.dumps(plan['search_space'])}")
    lines.append(f"  {'baseline':20s} {json.dumps(plan['baseline'])}")
    lines.append(f"  {'optimizer':20s} {json.dumps(plan['optimizer'])}")
    lines.append(f"  {'budget':20s} {json.dumps(plan['budget'])}")
    for w in plan["warnings"]:
        lines.append(f"  warning: {w}")
    return "\n".join(lines)


DEFAULT_DEMO_CONFIG = "configs/demo.yaml"


def _config_path(path: str) -> str:
    """The demo configuration also ships inside the package, so `titan demo` works outside a checkout."""
    if path == DEFAULT_DEMO_CONFIG and not Path(path).is_file():
        packaged = Path(__file__).resolve().parent / "data" / "demo.yaml"
        if packaged.is_file():
            return str(packaged)
    return path


def _load(args: argparse.Namespace) -> LoadedConfig:
    output = getattr(args, "output", None)
    return load_config(_config_path(args.config), overrides=getattr(args, "set", None) or [], output_directory=output)


def _summary_text(summary: dict[str, Any], report: dict[str, str] | None) -> str:
    lines = []
    if summary.get("measurement_origin") == "simulated":
        lines.append("*** SYNTHETIC SOFTWARE DEMONSTRATION: all performance values are simulated ***")
    lines.append(f"study       {summary['study_id']}")
    lines.append(f"run dir     {summary['run_dir']}")
    lines.append(f"status      {summary['status']}  outcome={summary['outcome']}  stop={summary['search_stop_reason']}")
    lines.append(
        f"attempts    {summary['attempts_consumed']}/{summary['attempt_budget']} consumed; "
        f"{summary['trials']['search']} search trials ({summary['trials']['feasible']} feasible), "
        f"{summary['trials']['confirmation']} confirmation trials; sessions={summary['sessions']}"
    )
    inc = summary.get("incumbent")
    if inc:
        lines.append(
            f"incumbent   {inc['trial_id']} {inc['params']} {summary['objective']}={inc['objective']:.6g} "
            f"(via {inc['proposal_source']})"
        )
    else:
        lines.append("incumbent   none (no feasible configuration found)")
    conf = summary.get("confirmation") or {}
    if conf:
        ratio = conf.get("ratio_incumbent_over_baseline")
        lines.append(
            f"confirm     {conf.get('status')} verdict={conf.get('verdict')}"
            + (f" ratio={ratio:.4g}" if isinstance(ratio, (int, float)) else "")
        )
    if report:
        lines.append(f"report      {report.get('html') or report.get('md')}")
    return "\n".join(lines)


def _run_study(args: argparse.Namespace, *, mode: str, demo: bool = False) -> int:
    from .reporting import write_report
    from .study import Study

    loaded = _load(args)
    if demo and loaded.config.backend.kind != "synthetic":
        raise ConfigError("`titan demo` only runs synthetic-backend configurations; use `titan optimize`")
    plan = _plan(loaded)
    if args.dry_run:
        _emit(args, {"dry_run": True, "plan": plan}, _plan_text(plan))
        return EXIT_OK
    if demo and not args.json:
        sys.stdout.write("*** SYNTHETIC SOFTWARE DEMONSTRATION: the performance surface is simulated ***\n")
    command = "titan " + " ".join(shlex.quote(a) for a in sys.argv[1:])
    study = Study.create(loaded, command=command, mode=mode)
    try:
        summary = study.run()
        # still under the study's writer lock: no other process can change the study mid-report
        report = None if args.no_report else write_report(Path(summary["run_dir"]))
    finally:
        study.close()
    _emit(args, {"summary": summary, "report": report}, _summary_text(summary, report))
    return EXIT_OK


def cmd_doctor(args: argparse.Namespace) -> int:
    from .doctor import doctor

    rep = doctor()
    lane = rep["lane"]
    gpu = rep["gpu"]["management_visibility"]
    human = "\n".join(
        [
            f"TITAN {rep['titan_version']} · Python {rep['host']['python']} · {rep['host']['platform']}",
            f"CPU {rep['host']['cpu_model']} ({rep['host']['logical_cpus']} logical) · memory {rep['host']['memory_total_mib']} MiB"
            f" · disk free {rep['disk'].get('free_gib')} GiB",
            f"GPU management visibility: {gpu.get('available')} ({gpu.get('reason', gpu.get('output', ''))})",
            f"CUDA from this interpreter: {rep['gpu']['cuda_from_python']}",
            f"optional modules: {rep['optional_python_modules']}",
            f"tools: { {k: v.get('found') for k, v in rep['tools'].items()} }",
            f"recommended lane: {lane['lane']} — {lane['meaning']}",
        ]
    )
    _emit(args, rep, human)
    return EXIT_OK


def cmd_validate(args: argparse.Namespace) -> int:
    loaded = load_config(_config_path(args.config), overrides=args.set or [], output_directory=args.output)
    plan = _plan(loaded)
    _emit(args, {"valid": True, "plan": plan}, "configuration is valid\n" + _plan_text(plan))
    return EXIT_OK


def cmd_resume(args: argparse.Namespace) -> int:
    from .reporting import write_report
    from .study import Study, resolve_run

    run = resolve_run(args.run)
    if args.run == "latest" and not args.json:
        sys.stdout.write(f"resolved latest -> {run}\n")
    command = "titan " + " ".join(shlex.quote(a) for a in sys.argv[1:])
    study = Study.resume(run, command=command, accept_source_change=args.accept_source_change)
    try:
        summary = study.run()
        report = None if args.no_report else write_report(Path(summary["run_dir"]))
    finally:
        study.close()
    _emit(args, {"summary": summary, "report": report}, _summary_text(summary, report))
    return EXIT_OK


def cmd_inspect(args: argparse.Namespace) -> int:
    from .storage import StudyStore
    from .study import resolve_run, summarize_study

    run = resolve_run(args.run)
    store = StudyStore.open(run, readonly=True)
    try:
        summary = summarize_study(store)
        trials = [
            {
                "trial_id": t["trial_id"],
                "phase": t["phase"],
                "source": t["proposal_source"],
                "params": json.loads(t["params_json"]),
                "status": t["status"],
                "feasibility": t["feasibility"],
                "objective": t["objective_value"],
                "eligible": bool(t["eligible"]),
            }
            for t in store.trials()
        ]
    finally:
        store.close()
    sw = max([6] + [len(str(t["source"])) for t in trials])  # never truncate a proposal source
    lines = [
        _summary_text(summary, None),
        "",
        f"{'trial':6s} {'phase':12s} {'source':{sw}s} {'status':10s} {'feasible':10s} {'objective':>12s}  params",
    ]
    for t in trials:
        obj = "n/a" if t["objective"] is None else f"{t['objective']:.6g}"
        lines.append(
            f"{t['trial_id']:6s} {t['phase']:12s} {str(t['source']):{sw}s} {t['status']:10s} "
            f"{str(t['feasibility']):10s} {obj:>12s}  {t['params']}"
        )
    _emit(args, {"summary": summary, "trials": trials}, "\n".join(lines))
    return EXIT_OK


def cmd_report(args: argparse.Namespace) -> int:
    from .reporting import write_report
    from .study import resolve_run

    run = resolve_run(args.run)
    formats = ("md", "html") if args.format == "both" else (args.format,)
    written = write_report(run, formats=formats)
    _emit(args, {"written": written}, "\n".join(f"wrote {k}: {v}" for k, v in written.items()))
    return EXIT_OK


def cmd_verify(args: argparse.Namespace) -> int:
    from .study import resolve_run
    from .verify import verify_study

    run = resolve_run(args.run)
    res = verify_study(run, check_report=not args.skip_report)
    lines = [f"verify {res['run_dir']}: {'OK' if res['ok'] else 'FAILED'} {res.get('summary')}"]
    for c in res["checks"]:
        lines.append(f"  [{c['status'].upper():4s}] {c['name']}: {c['details'][0] if c['details'] else ''}")
        for d in c["details"][1:6]:
            lines.append(f"         {d}")
    _emit(args, res, "\n".join(lines))
    return EXIT_OK if res["ok"] else EXIT_FAILURE


def cmd_transfer_study(args: argparse.Namespace) -> int:
    from .transfer_study import run_transfer_study

    result = run_transfer_study(
        Path(args.config), output=Path(args.output), overrides=args.set or [], dry_run=args.dry_run
    )
    _emit(args, result, result.get("text", pretty_json(result)))
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="titan",
        description="TITAN: auditable, budget-aware inference configuration search with workload-transfer warm starts.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"titan {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def common(sp: argparse.ArgumentParser, *, json_flag: bool = True) -> None:
        if json_flag:
            sp.add_argument("--json", action="store_true", help="print one machine-readable JSON document")

    sp = sub.add_parser("doctor", help="report what this environment can run (GPU evidence is graded)")
    common(sp)
    sp.set_defaults(func=cmd_doctor)

    sp = sub.add_parser("validate-config", help="validate a configuration and print the sanitized execution plan")
    sp.add_argument("config")
    sp.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a setting (repeatable)")
    sp.add_argument("--output", help="override artifacts.output_directory")
    common(sp)
    sp.set_defaults(func=cmd_validate)

    for name, mode, help_text, demo in (
        ("demo", "optimize", "run the clearly-labelled synthetic demonstration study", True),
        ("optimize", "optimize", "run a budgeted configuration search", False),
        ("benchmark", "benchmark", "measure the configured baseline only (smoke test / characterisation)", False),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--config", required=(name != "demo"), default=DEFAULT_DEMO_CONFIG if name == "demo" else None)
        sp.add_argument("--output", help="study directory (must not exist or be empty)")
        sp.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a setting (repeatable)")
        sp.add_argument("--dry-run", action="store_true", help="validate and print the plan without running")
        sp.add_argument("--no-report", action="store_true", help="skip report generation at the end")
        common(sp)
        sp.set_defaults(func=lambda a, _m=mode, _d=demo: _run_study(a, mode=_m, demo=_d))

    sp = sub.add_parser("resume", help="continue an interrupted study with its remaining budget")
    sp.add_argument("--run", required=True, help="study directory, or 'latest' (newest under ./runs)")
    sp.add_argument(
        "--accept-source-change",
        action="store_true",
        help="continue even though TITAN's source changed since creation (recorded in the study)",
    )
    sp.add_argument("--no-report", action="store_true")
    common(sp)
    sp.set_defaults(func=cmd_resume)

    sp = sub.add_parser("inspect", help="summarise a study from its saved state")
    sp.add_argument("--run", required=True)
    common(sp)
    sp.set_defaults(func=cmd_inspect)

    sp = sub.add_parser("report", help="regenerate the report from saved artifacts (never re-runs experiments)")
    sp.add_argument("--run", required=True)
    sp.add_argument("--format", choices=("md", "html", "both"), default="both")
    common(sp)
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("verify", help="check schemas, hashes, references, terminal outcomes and recomputed metrics")
    sp.add_argument("--run", required=True)
    sp.add_argument("--skip-report", action="store_true", help="do not compare the saved report data")
    common(sp)
    sp.set_defaults(func=cmd_verify)

    sp = sub.add_parser("transfer-study", help="run a grouped-holdout workload-transfer comparison")
    sp.add_argument("--config", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--set", action="append", metavar="KEY=VALUE")
    sp.add_argument("--dry-run", action="store_true")
    common(sp)
    sp.set_defaults(func=cmd_transfer_study)
    return p


def _install_termination_handlers() -> None:
    """SIGTERM and SIGHUP take the same checkpointed path as Ctrl-C.

    Without this, ``kill``, ``docker stop``, a CI timeout or a closed terminal would end TITAN without
    stopping the server it owns (the server runs in its own session, so the signal does not reach it).
    The first signal raises ``KeyboardInterrupt`` in the main thread: the running attempt is cancelled,
    its server stopped and the attempt recorded as interrupted. Repeats are ignored so that this
    cleanup can finish; a supervisor that cannot wait escalates to SIGKILL, after which ``titan resume``
    reconciles any recorded process.
    """
    import signal

    from .errors import TerminationRequested

    seen = {"signal": False}

    def _handler(signum: int, frame: Any) -> None:
        if seen["signal"]:
            return
        seen["signal"] = True
        raise TerminationRequested(signal.Signals(signum).name)

    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is None:  # SIGHUP does not exist on Windows
            continue
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):  # not the main thread (embedded use): leave the default
            pass


def _stderr(text: str) -> None:
    try:
        sys.stderr.write(text)
    except (OSError, ValueError):  # the terminal may be gone (SIGHUP)
        pass


def main(argv: list[str] | None = None) -> int:
    from .study import StudyInterrupted

    parser = build_parser()
    args = parser.parse_args(argv)
    _install_termination_handlers()
    try:
        return int(args.func(args))
    except StudyInterrupted as exc:
        _stderr(f"titan: {exc}\n")
        return EXIT_INTERRUPTED
    except KeyboardInterrupt:
        _stderr("titan: interrupted\n")
        return EXIT_INTERRUPTED
    except TitanError as exc:
        if getattr(args, "json", False):
            sys.stdout.write(
                pretty_json(
                    {
                        "error": type(exc).__name__,
                        "message": exc.message,
                        "details": exc.details,
                        "exit_code": exc.exit_code,
                    }
                )
            )
        sys.stderr.write(f"titan: error: {exc.render()}\n")
        return exc.exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
