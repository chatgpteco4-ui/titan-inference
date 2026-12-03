"""Exception hierarchy with documented process exit codes.

Every user-facing failure maps to one stable exit code so scripts and CI can
react to the *kind* of failure without parsing messages:

====  =========================================================================
code  meaning
====  =========================================================================
0     success (verification passed, study finished or nothing left to do)
1     generic failure, including failed verification
2     command-line usage error (unknown option, missing argument)
3     invalid study configuration (rejected before any expensive work)
4     output directory already exists (TITAN never overwrites silently)
5     missing capability: optional dependency, binary, GPU or unsupported feature
6     resume refused: protocol, schema or source changes invalidate the study
7     study is locked by another live TITAN process
130   interrupted (SIGINT, SIGTERM or SIGHUP); state was checkpointed
====  =========================================================================
"""

from __future__ import annotations

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2
EXIT_CONFIG = 3
EXIT_OUTPUT_EXISTS = 4
EXIT_CAPABILITY = 5
EXIT_RESUME_INCOMPATIBLE = 6
EXIT_LOCKED = 7
EXIT_INTERRUPTED = 130


class TerminationRequested(KeyboardInterrupt):
    """SIGTERM or SIGHUP delivered to TITAN: handled exactly like Ctrl-C, recorded with the signal's name."""

    def __init__(self, signal_name: str):
        super().__init__(signal_name)
        self.signal_name = signal_name


def interruption_label(exc: BaseException) -> str:
    """Who interrupted: "the user" for Ctrl-C (SIGINT), else the signal's name."""
    return exc.signal_name if isinstance(exc, TerminationRequested) else "the user"


class TitanError(Exception):
    """Base class for errors that the CLI reports with a stable exit code."""

    exit_code = EXIT_FAILURE

    def __init__(self, message: str, *, details: list[str] | None = None):
        super().__init__(message)
        self.message = message
        self.details = list(details or [])

    def render(self) -> str:
        if not self.details:
            return self.message
        lines = [self.message]
        lines.extend(f"  - {d}" for d in self.details)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.render()


class ConfigError(TitanError):
    """The study configuration is invalid; nothing was executed."""

    exit_code = EXIT_CONFIG


class OutputExistsError(TitanError):
    exit_code = EXIT_OUTPUT_EXISTS


class CapabilityError(TitanError):
    """A requested capability (dependency, binary, GPU, feature) is unavailable."""

    exit_code = EXIT_CAPABILITY


class UnsupportedFeatureError(CapabilityError):
    """A documented-but-unimplemented feature was requested; TITAN never substitutes silently."""


class ResumeIncompatibleError(TitanError):
    exit_code = EXIT_RESUME_INCOMPATIBLE


class StudyLockedError(TitanError):
    exit_code = EXIT_LOCKED


class StateError(TitanError):
    """The persisted study state is inconsistent (e.g. a conflicting terminal record)."""


class TerminalConflictError(StateError):
    """An attempt already has a terminal record; a later, different result is refused."""


class MetricError(TitanError):
    """Raw request records cannot support the requested metric (malformed or inconsistent)."""


class BackendError(TitanError):
    """A backend failed in a way that the study engine records as an attempt failure."""

    def __init__(self, message: str, *, failure_class: str = "unknown", details: list[str] | None = None):
        super().__init__(message, details=details)
        self.failure_class = failure_class


class VerificationError(TitanError):
    exit_code = EXIT_FAILURE
