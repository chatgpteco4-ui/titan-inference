# Architecture

```text
                     ┌────────────────────────── titan CLI (cli.py) ───────────────────────────┐
                     │ doctor · validate-config · demo · optimize · benchmark · resume ·       │
                     │ inspect · report · verify · transfer-study                              │
                     └──────────────┬──────────────────────────────────────────────┬──────────┘
                                    │ LoadedConfig (validated, effective, hashed)  │
            ┌───────────────────────▼──────────────┐                    ┌──────────▼──────────┐
            │ Study engine (study.py)              │                    │ Reports (reporting, │
            │  search → confirmation → finalise    │                    │ svgplot) · verify   │
            │  retries · budgets · fault injection │                    │ read-only on state  │
            └───┬──────────────┬───────────────┬───┘                    └──────────▲──────────┘
     proposals  │              │ attempts      │ state transitions               │
   ┌────────────▼──────┐ ┌─────▼────────────┐ ┌▼──────────────────────────────────┴───────┐
   │ Optimizers        │ │ Backends         │ │ StudyStore (storage.py)                   │
   │ random · grid ·   │ │ synthetic (DES)  │ │ SQLite: meta, sessions, trials, attempts, │
   │ TPE (Optuna) ·    │ │ replay           │ │ events, processes · flock writer lock ·   │
   │ transfer warm     │ │ live: llama.cpp, │ │ heartbeat · immutable attempt artifacts   │
   │ start             │ │ vLLM, endpoint   │ │ (outcome.json, requests.jsonl, raw logs)  │
   └───────────────────┘ │ + load generator │ └───────────────────────────────────────────┘
                         │   native | AIPerf│
                         └──────────────────┘
```

## Responsibilities

| Responsibility | Modules | Key contract |
|---|---|---|
| Specification | `config.py`, `searchspace.py`, `workload.py` | unknown keys rejected; relationships validated; protocol hash excludes only location/prose |
| Evaluation | `backends/*` | a backend returns **raw per-request records** + evidence; it never computes headline metrics |
| Optimisation | `optimizers/*` | `suggest(seed, history, k)` is pure; state = observation log |
| State | `storage.py`, `budgets.py`, `procs.py`, `hostlock.py`, `study.py` | single writer; consumed-at-launch budgets; owned processes proven by `(pid, start_ticks)` |
| Analysis | `metrics.py`, `stats.py`, `transfer_study.py` | definitions in docs/methodology.md; every number recomputable |
| Interface | `cli.py`, `reporting.py`, `svgplot.py`, `verify.py`, `doctor.py` | reports rebuilt from artifacts only; documented exit codes |

## A study directory

```text
runs/<study>/
  manifest.json            static inputs and their hashes (effective config, workloads)
  effective_config.json    exactly what ran (file + overrides + defaults), hashed
  workloads/{search,confirmation}.json   request lists with checksums and descriptors
  study.sqlite             authoritative state (rollback journal, synchronous=FULL)
  study.lock               flock target (single writer); heartbeat.json (1 s)
  quality_reference.json   greedy reference outputs (live backends)
  attempts/A00001/         outcome.json, requests.jsonl[.gz], server.log, aiperf/*, ...
  report/                  report.md, report.html, figures/*.svg, report_data.json
```

## State machine and crash safety

```text
attempt:  pending ──launch (budget charged)──► running ──► succeeded | failed | interrupted
             └──never launched (resume)──► cancelled (free)
trial:    running ──► complete | failed | interrupted | incomplete (budget ran out mid-trial)
study:    created ──► searching ──► confirming ──► finalizing ──► completed
```

Writes follow *artifact first, record second*: outcome and request files are written atomically
(temp file, fsync, rename, directory fsync) **before** the terminal database record that stores
their SHA-256. A crash between the two leaves an attempt `running` with orphan-but-preserved
files; `resume` relabels it `interrupted` (consumed), lists the partial files in an event, and
retries the repetition. A terminal record is written once; a later, different result (e.g. a
backend thread finishing after its trial timeout) is refused and logged as
`late_result_rejected`.

Owned processes are registered with `(pid, start_ticks)` from `/proc/<pid>/stat`. On resume a
recorded process is terminated only if both still match; a reused PID is left alone and
reported. Pre-existing servers are never touched.

## Assumptions and limits

* Local POSIX filesystem for study directories (`flock`, `fsync`, atomic `rename`). Synced or
  network folders (OneDrive, Dropbox, NFS/SMB) are unsupported for writers.
* Linux is the tested platform (Python 3.13 here; 3.10+ declared). The Windows code paths
  (`msvcrt` lock, no `/proc` identity) exist but are untested; llama.cpp/vLLM runs on Windows
  should use WSL2.
* The host lock coordinates TITAN processes only; unrelated load is detected (load average) but
  not prevented.

## Reports

Reports are plain Markdown plus a self-contained HTML file with inline SVG figures (no
JavaScript, no external assets). Chart colours follow a validated categorical palette (blue,
orange, aqua, yellow in fixed order); state is encoded by marker *shape* plus a legend label
(feasible ●, infeasible ▲, failed ×), never by colour alone; every mark carries a hover title
and every figure has a table with the same numbers. Simulated studies carry a banner at the top
of every report.
