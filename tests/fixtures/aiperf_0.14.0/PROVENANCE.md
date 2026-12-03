# Provenance of the AIPerf 0.14.0 fixtures

These files are **real tool outputs**, not hand-authored. They were produced on 2026-12-03 in the
TITAN build container (Ubuntu 24.04, 2 vCPU Intel Xeon @ 2.30 GHz, no GPU) by AIPerf 0.14.0
(installed from PyPI into an isolated venv) benchmarking a task-owned llama.cpp `llama-server`
(build `b1-32da68d`, CPU, 1 thread, `--parallel 2`, `--no-cache-prompt`, loopback port 18081)
serving `bartowski/SmolLM2-135M-Instruct-GGUF` file `SmolLM2-135M-Instruct-Q8_0.gguf`
(revision 09816acd…, sha256 5a1395…6bba83, Apache-2.0). The tokenizer was
`HuggingFaceTB/SmolLM2-135M-Instruct` at revision 12fd25f7…. Server pinned to CPU 1, AIPerf to CPU 0.

| File | Origin |
|---|---|
| `trace.jsonl` | the mooncake trace TITAN-style input: 12 requests, 300 ms apart, 64 input / 16 output tokens, unique hash ids |
| `ok_profile_export.jsonl` | `--export-level raw` run, request timeout 30 s: 12 successful records |
| `goodput_profile_export.jsonl`, `goodput_profile_export_aiperf.json` | same trace with `--goodput "time_to_first_token:120 request_latency:5000"`, `--export-level records` |
| `timeouts_profile_export.jsonl` | same trace with `--request-timeout-seconds 0.15`: every request errored with `TimeoutError` (AIPerf exited 1 and wrote no summary) |

Command (successful run):

```
aiperf profile --model smol --url http://127.0.0.1:18081 --endpoint-type completions --streaming \
  --tokenizer <local SmolLM2 tokenizer dir> --custom-dataset-type mooncake_trace --input-file trace.jsonl \
  --fixed-schedule --extra-inputs ignore_eos:true --extra-inputs cache_prompt:false --export-level raw \
  --artifact-dir art --random-seed 7 --request-timeout-seconds 30 --ui-type none --workers-max 1
```

Checksums: see `SHA256SUMS`. The performance numbers inside these files describe a 135M-parameter
model on a shared 2-vCPU cloud container and are used only to test the parser contract.
