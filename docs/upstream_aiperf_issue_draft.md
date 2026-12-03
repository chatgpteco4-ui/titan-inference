# Upstream issue draft for AIPerf (not submitted)

> Status: **local draft only.** Nothing has been posted. Before filing: read AIPerf's
> contribution guidelines, search existing issues, and re-run the reproduction on the latest
> release — file it only if the problem still reproduces there.

## Title

Per-record export of `--fixed-schedule` runs lacks each request's scheduled time (schedule origin
is only available as a naive local `start_time` string)

## Problem

With `--custom-dataset-type mooncake_trace --fixed-schedule --export-level records|raw`, each
record in `profile_export.jsonl` carries wall-clock epoch nanoseconds (`credit_issued_ns`,
`request_start_ns`, `request_end_ns`, …) and the conversation index, but not the request's
**scheduled** time or the schedule's **origin**. A consumer that wants per-request dispatch lag
(issue time − scheduled time), or schedule-relative latencies, has to reconstruct the origin.

The summary file does contain `start_time`, but as an ISO string in the machine's local time
zone without an offset and at microsecond resolution (`"2026-12-03T00:56:22.568433"` on a host
set to PST), so aligning it with the records' UTC epoch nanoseconds depends on knowing the
producing host's time zone. AIPerf clearly knows the origin internally: it reports
`replay_sched_lag_p50/p99` in the summary.

## Reproduction (AIPerf 0.14.0)

Fixture files in this repository: `tests/fixtures/aiperf_0.14.0/` (real AIPerf outputs; see its
`PROVENANCE.md` for the exact command, engine and model).

1. 12-request trace, 300 ms apart (`trace.jsonl`), replayed with `--fixed-schedule
   --export-level records --goodput "time_to_first_token:120 request_latency:5000"`.
2. Reconstructing the origin the only way the records allow — `min_i(credit_issued_ns_i −
   timestamp_ms_i × 10⁶)`, i.e. assuming the earliest dispatch had zero lag — gives 12
   per-request lags with a nearest-rank median of 0.338 ms and a maximum of 0.916 ms.
3. AIPerf's own summary for the same run reports `replay_sched_lag_p50` = 0.488 ms and
   `replay_sched_lag_p99` = 2.226 ms — larger than every reconstructed lag. AIPerf evidently
   measures lag against an origin and/or timestamps that the export does not contain, and a
   consumer cannot reconcile the two from the exported files.
4. The summary `start_time` converts to 08:56:22.568433 UTC only once the host's UTC−8 offset is
   known; the reconstructed origin is 08:56:22.568606 UTC (0.17 ms later).

The discrepancy is sub-millisecond on this run, but lag matters most precisely when the client
is overloaded, and it cannot be measured independently from the exported files alone.

## Proposed change (small, backwards compatible)

* Add the scheduled time to each record's metadata for fixed-schedule runs, e.g.
  `scheduled_ns` (absolute epoch ns) — or `schedule_origin_ns` once per export plus the existing
  trace timestamp.
* Optionally also emit a time-zone-aware `start_time` (or `start_time_ns`) in the summary.

## Validation

* Per-record `credit_issued_ns − scheduled_ns` should reproduce the summary's
  `replay_sched_lag_p50/p99` exactly on the fixture run.
* Existing consumers are unaffected (new optional fields).

## How TITAN copes today

`titan_inference/backends/aiperf.py` reconstructs the origin as above, labels it as a
reconstruction in the attempt's evidence, keeps AIPerf's own summary verbatim as
`aiperf_original`, and uses each request's own start (`request_start_ns`) as the latency origin,
so TTFT and end-to-end latency do not depend on the reconstruction. Only TITAN's reported client
lag does: it is measured from the reconstructed schedule to `request_start_ns`, so it includes
AIPerf's credit-to-request time and cannot include any lag of the earliest dispatch. It is
therefore not directly comparable with AIPerf's `replay_sched_lag_*`.
