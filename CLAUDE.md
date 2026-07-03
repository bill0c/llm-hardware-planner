# llm-hardware-planner — project journal

## Purpose
A capacity-planning calculation engine for deploying open-source LLMs, and the
backend for an artificialanalysis-style dashboard. Answers: for a given open
model + config, what hardware is required; how the config moves the hardware when
you change parameters (quant / context / batch); and what config meets a given
performance target (tokens/s, latency). Covers `serving` (vLLM-style) and `local`
(single-card) scenarios.

## Current status
- **Engine complete and tested** (first pass). Pure-stdlib Python, no API keys.
  - `engine/specs.py` — ModelSpec / GPUSpec / Workload + `Workload.preset()` for
    the two scenarios; QUANT_BYTES table.
  - `engine/memory.py` — weights + KV cache + overhead. GQA/MQA/MLA + MoE aware.
  - `engine/performance.py` — roofline: compute-bound prefill (TTFT),
    bandwidth-bound decode with batch + tensor-parallel scaling.
  - `engine/estimator.py` — `plan()`, `min_gpus_to_fit()`, `sweep()`,
    `solve_min_gpus_for_throughput()`.
  - `cli.py` — `list` / `plan` / `sweep` / `solve`.
  - `data/models.json`, `data/gpus.json` — seed catalogs.
  - `tests/test_engine.py` — calibration + sanity tests.
- **Dashboard built** — `build_dashboard.py` reads `data/*.json` and emits a
  standalone `dashboard.html` (single file, Chart.js from cdnjs, no server). Live
  controls (model/GPU/scenario/quant/context/batch/prompt) → memory breakdown,
  GPU count, TTFT, throughput, cost, bottleneck. Two charts: context→hardware
  sweep, and quant cost-vs-throughput Pareto. Inline JS engine mirrors
  `engine/*.py`; parity asserted by `tests/parity_node.mjs` vs `tests/parity_ref.py`
  (verified identical across 5 cases).
- **Catalog expanded** — 15 models (added Llama3.2-3B, Qwen2.5-32B, Gemma2 9B/27B
  with head_dim=256/128, Phi-3, Command-R full-MHA, DeepSeek-R1) and 11 GPUs
  (added MI325X, B200, GH200, RTX 5090).

## Key decisions
- **Analytical roofline, not a profiler.** Deliberately first-order (±20–30%) so
  it can answer "what if" instantly across the whole parameter space; real
  benchmarks are meant to *calibrate* the efficiency knobs, not replace the model.
- **Data-driven catalogs** (JSON) so models/GPUs/prices are editable without code.
- **MoE:** weights sized by `params_total_b`, compute/decode by `params_active_b`.
- **MLA (DeepSeek):** `kv_bytes_per_token_override` bypasses the GQA formula.
- **Two-regime split** (prefill compute-bound / decode bandwidth-bound) is the core
  insight the dashboard visualizes — including a `decode_bottleneck` flag.
- Pure stdlib for the engine; `pytest` only for tests → trivially portable.

## Known issues / gotchas
- GPU `tflops` are dense effective peaks; vendor sparsity numbers differ ~2x. Edit
  `data/gpus.json` if you prefer marketed figures.
- Prices in `gpus.json` drift fast — treat as rough.
- Ignores chunked prefill, speculative decoding, prefix caching, PCIe vs NVLink
  detail. `tp_efficiency` is a single lumped factor.

## Data & external resources
- Inspiration/reference: https://artificialanalysis.ai/leaderboards/models
- Catalogs live in `data/`. No secrets. venv in `.venv/` (gitignored).

## Deployment
- **Architecture: no backend.** `dashboard.html` is fully client-side — the JS
  engine does all compute in the visitor's browser; catalogs are baked in at build
  time. Python (engine/cli/calibrate) is only for local use, tests, and building
  the HTML. So the default deploy is pure static hosting.
- **GitHub Pages** is wired up: `.github/workflows/deploy.yml` rebuilds
  `dashboard.html` from `data/*.json` on every push to `main` and publishes
  `_site/index.html`. User steps in `DEPLOY.md` (create repo → push → Settings →
  Pages → Source: GitHub Actions → public URL at `<user>.github.io/<repo>/`).
- Only move to the FastAPI-backend path if runtime data changes, persistence,
  auth, or a public API are needed (none required today).

## Next steps
- Calibrate `mfu`/`mbu`/`tp_efficiency` against real vLLM benchmarks; add a
  benchmark table to `tests/` as anchors.
- Dashboard polish: model-vs-model compare view; multi-GPU-type Pareto (which GPU
  is cheapest for a given SLA); export config as JSON/CLI command.
- Add B200/GH200 real measured TFLOPS once available; add Qwen3 / Llama 4 when in
  knowledge. Keep JS engine in sync with Python (parity test guards this).
- Remember: `build_dashboard.py` must be re-run after editing `data/*.json`.
