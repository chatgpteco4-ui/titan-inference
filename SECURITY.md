# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | yes — early-stage research prototype; fixes land on `main` and in the next patch release |

## Reporting a vulnerability

Please do **not** open a public issue for a security problem. Use GitHub's private vulnerability
reporting: **Report a vulnerability** on the repository's
[Security tab](https://github.com/chatgpteco4-ui/titan-inference/security/advisories/new) (enabled
for this repository). Include the affected version or commit, a minimal reproduction, and the
impact you observed. You should receive an acknowledgement within a few days; fixes are released as
patch versions with a changelog entry.

## Scope and threat model

TITAN starts local inference servers and sends load to endpoints. The relevant safeguards are:

* processes are started from argument arrays, never through a shell;
* configuration paths must resolve under authorised roots (`TITAN_ALLOWED_ROOTS`);
* load is sent to a non-loopback endpoint only with an explicit `authorization` block, within its
  declared rate and concurrency;
* credentials are read from named environment variables, rejected when written literally into a
  configuration (including engine arguments, as `--api-key=VALUE` or `--api-key VALUE`), never sent
  in clear text to a non-loopback endpoint (https is required there), and never written to
  configuration previews, logs or reports;
* only processes recorded by `(pid, start_ticks)` are ever terminated.

Study directories contain host names, absolute paths and command lines. Review them before you
share or publish one. The audit behind this policy is in
[docs/release/SECURITY_AUDIT.md](docs/release/SECURITY_AUDIT.md).
