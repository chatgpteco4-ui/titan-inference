# Runbook: CPU lane (executed here) and GPU lane (not executed here)

## 0. Decide what you are allowed to run

* Use hardware you own or are explicitly authorised to use. TITAN never starts paid compute.
* Run one measurement per physical device at a time. TITAN's host lock enforces this among TITAN
  processes; close other heavy work yourself (IDE indexing, browsers with video, other benchmarks).
* `titan doctor --json` grades GPU evidence: driver visibility (`nvidia-smi`) ≠ CUDA from this
  Python ≠ a working serving backend. Only a successful attempt proves the last.

## 1. CPU lane: llama.cpp + small model (what produced this repository's measured results)

```bash
scripts/fetch_cpu_lane_assets.sh /path/to/titan-external   # ~150 MB model + llama.cpp build (~10 min, 2 cores)
export TITAN_ALLOWED_ROOTS=/path/to/titan-external          # authorise paths outside the repo
# edit configs/cpu_llamacpp.yaml: server_binary and model_path under that directory
titan validate-config configs/cpu_llamacpp.yaml
titan benchmark --config configs/cpu_llamacpp.yaml --output runs/cpu-smoke   # baseline only
titan optimize  --config configs/cpu_llamacpp.yaml --output runs/cpu-study   # search + confirmation
titan verify --run runs/cpu-study
```

The script pins llama.cpp to a commit and the model to a Hugging Face revision with a SHA-256
check. The model (Apache-2.0) is downloaded, never redistributed. On a 2-vCPU machine the config
pins the server to CPU 1 and the load generator to CPU 0. Adjust `server_cpu_affinity`,
`load_generator.cpu_affinity` and `threads` to your machine.

Then choose the arrival rate by a rule you write down **before** the search. Do not tune the rate
until the baseline fails: that makes a `confirmed_baseline_infeasible` verdict true by
construction (an earlier version of this runbook recommended exactly that). One defensible rule:
measure the engine's *default* configuration with `titan benchmark` at a few rates, and fix the
study's rate at a declared fraction (for example 80 %) of the highest rate at which the default
still meets the SLOs. Use cohorts large enough that the realised rate stays close to the nominal
one: with 48 Poisson arrivals, four samples of the same 1.0 req/s distribution arrived at
0.65–1.56 req/s and the verdict flipped with them (evidence § E7).

Optional AIPerf as the load generator:

```bash
python -m venv .venv-aiperf && .venv-aiperf/bin/pip install "aiperf==0.14.0"
# in the config: load_generator: {kind: aiperf, executable: /abs/path/.venv-aiperf/bin/aiperf,
#                                 tokenizer: /abs/path/to/tokenizer-dir, workers_max: 1, cpu_affinity: [0]}
```

AIPerf adds ~10–15 s of start-up per attempt (it launches several services); account for it in
`trial_seconds` and the active-time budget.

## 2. GPU lane: vLLM (implemented, unit-tested against a fake CLI, **not executed here**)

Prerequisites: Linux (or WSL2) with an NVIDIA GPU, a CUDA-enabled vLLM install, enough GPU memory
for the chosen model at fixed precision, and a model whose licence you accept.

1. Install TITAN into the **same** environment as vLLM: `pip install -e ".[tpe]"`.
2. `titan doctor --json` — expect `lane: C` once `nvidia-smi` and `torch.cuda.is_available()` both
   succeed and `vllm` is on PATH.
3. Copy `configs/gpu_smoke.example.yaml`, set `backend.model`, `model_source` (repository,
   revision, licence), replace the baseline with your installed vLLM's defaults
   (`vllm serve --help=all`), set `template_incomplete: false`.
4. Smoke: `titan benchmark --config my_gpu.yaml --output runs/gpu-smoke`. Check in
   `attempts/*/outcome.json` that `effective_config_verified` is true (TITAN parses
   `max_num_seqs=`/`max_num_batched_tokens=` from the server log; if your vLLM version prints them
   differently the keys are listed as *unverifiable*, and you should extend the parser).
5. Study: `titan optimize --config my_gpu.yaml --output runs/gpu-study`, then `titan verify`.
6. Native-tool baseline (needed before any "better than vLLM's sweep" claim): run
   `vllm bench sweep serve` over the same `max_num_seqs × max_num_batched_tokens` grid with the same
   workload lengths and rate, then compare the best *feasible* configuration under TITAN's metric
   definitions (export its per-request results or re-measure the chosen configurations with
   `titan benchmark`).

Expected GPU-specific protocol details (already supported by the config schema):
`warmup_requests` > 0 (CUDA graph capture and allocator warm-up), `cache_policy:
fresh_server_per_attempt`, prefix caching disabled unless it is itself a declared parameter, and
`gpu_memory_utilization` held fixed. Do not alter clocks or power limits. Energy, memory and
kernel investigations are separate experiments with their own protocols (see docs/limitations.md).

## 3. Transfer study on new hardware

```bash
titan transfer-study --config configs/transfer/cpu_study.yaml --output runs/transfer-cpu --dry-run
titan transfer-study --config configs/transfer/cpu_study.yaml --output runs/transfer-cpu
```

With `allow_live_grid_generation: true` the harness measures every task's exhaustive grid first
(here: 4 tasks × 16 configurations × 2 repetitions ≈ 128 attempts ≈ 75 minutes on 2 vCPUs) and
is resumable: re-running the same command continues where it stopped. A *hardware*-transfer study
needs grids measured on at least two genuinely different devices and a held-out-device split;
adding a GPU-name column to a dataset does not create one.

## 4. A personal Windows machine

Nothing in this repository was executed on a personal machine; its hardware is therefore
**unknown** to the evidence here. Two routes exist:

* **Tune a server TITAN starts** (the configuration search proper): run llama.cpp or vLLM inside
  WSL2 and follow § 1 or § 2. Keep the study directory on the WSL2 Linux filesystem, not on a
  synced Windows folder (OneDrive and similar break `flock`/`fsync` assumptions).
* **Observe a server you already run** (for example a local OpenAI-compatible endpoint): the
  `openai_endpoint` backend measures it once the endpoint is explicitly authorised in the config
  (`backend.authorization`: owner, who authorised it, maximum request rate and concurrency;
  non-loopback URLs need `allow_non_loopback: true`). It cannot change that server's settings,
  because TITAN does not own the process, so `search_space` must be empty and the study is a
  `titan benchmark` characterisation, not a search.
