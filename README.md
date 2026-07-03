# llm-hardware-planner

[![Deploy](https://github.com/bill0c/llm-hardware-planner/actions/workflows/deploy.yml/badge.svg)](https://github.com/bill0c/llm-hardware-planner/actions/workflows/deploy.yml)

**[▶ Live demo](https://bill0c.github.io/llm-hardware-planner/)** — interactive dashboard, runs entirely in your browser.

A capacity-planning **calculation engine** for deploying open-source LLMs. Given a
model, a target GPU, and a workload, it estimates the memory footprint and the
achievable performance (TTFT + decode throughput), and solves the two questions
an artificialanalysis-style dashboard should answer:

- **Change a parameter** (quantization, context length, batch size) → how does the
  required hardware move?
- **Change a performance target** (tokens/s, latency) → what configuration meets it?

It covers **two scenarios** out of the box: `serving` (vLLM-style continuous
batching, high concurrency) and `local` (single-card, quantization-first).

## How it works

Memory (`engine/memory.py`):

```
total = weights + kv_cache + overhead
weights  = total_params * bytes_per_weight        # MoE: all experts resident
kv_cache = kv_bytes_per_token * context_len * batch   # GQA / MQA / MLA aware
```

Performance — roofline (`engine/performance.py`):

- **Prefill / TTFT** is compute-bound → gated by TFLOPS × MFU.
- **Decode** is memory-bandwidth-bound → `agg_tokens/s = batch / ((weights + batch*kv) / bandwidth)`.

This split is the whole point: it explains why raising throughput often means a
higher-**bandwidth** GPU (H200 / MI300X) rather than a higher-FLOPS one.

## Quick start

```bash
cd llm-hardware-planner
python3.13 -m venv .venv           # or python3.11
source .venv/bin/activate
pip install pytest                 # engine itself is pure stdlib

python cli.py list
python cli.py plan  --model llama31-70b --gpu h100_80g_sxm --scenario serving
python cli.py plan  --model llama31-8b  --gpu rtx4090_24g  --scenario local
python cli.py sweep --model llama31-8b  --gpu a100_80g_sxm --knob context_len --values 4096,16384,65536,131072
python cli.py solve --model qwen25-72b  --gpu h100_80g_sxm --target-tps 40

# which GPU is cheapest to meet an SLA? (ranks the whole catalog)
python cli.py recommend --model llama31-70b --target-tps 30 --max-ttft-ms 300

# back-solve the efficiency knobs from measured benchmarks
python cli.py calibrate            # dry run: prints implied mbu/mfu per anchor
python cli.py calibrate --write    # save to data/calibration.json (engine+dashboard use it)

pytest -q
```

## Calibration

The roofline model has two efficiency knobs that absorb everything it doesn't
simulate at the kernel level: `mbu` (sets decode throughput) and `mfu` (sets
TTFT). Put your measured vLLM/TRT-LLM numbers in `data/benchmarks.json`, then
`cli.py calibrate --write` back-solves both (throughput is linear in `mbu`, TTFT
inversely linear in `mfu`) and writes `data/calibration.json`. From then on
`Workload.preset()` and the dashboard automatically use the calibrated values.
The seed benchmark rows are illustrative placeholders — replace with your own.

## SLA recommender

`cli.py recommend` (and the dashboard's "Cheapest GPU for your SLA" panel) sweep
the entire GPU catalog: for each GPU it finds the fewest units that both fit the
model and meet the SLA (min tok/s/user, optional TTFT and aggregate bounds), then
ranks by hardware cost. This is how you answer "given my latency target, what's
the cheapest way to serve this model."

## Interactive dashboard

```bash
python build_dashboard.py      # reads data/*.json -> writes dashboard.html
open dashboard.html            # single file, no server needed
```

`dashboard.html` is fully client-side: pick model / GPU / scenario, drag the
context / batch / prompt sliders, and it live-recomputes the memory breakdown,
GPU count, TTFT, throughput, cost, and the decode bottleneck (weights vs KV).
Three panels of charts: **context-length → hardware** (KV cache driving GPU
count), a **quantization cost-vs-throughput Pareto**, and **Cheapest GPU for your
SLA** (ranked table + scatter across the whole catalog). If `data/calibration.json`
exists it's baked in and a "calibrated knobs" badge shows. Its inline JS engine
mirrors `engine/*.py`; `tests/parity_node.mjs` + `tests/parity_ref.py` assert the
two produce identical numbers for both `plan` and `recommend`
(`node tests/parity_node.mjs`).

## Data

- `data/models.json` — open-source model architectures (layers, hidden, KV heads,
  MoE active/total, MLA override). Extend by adding entries.
- `data/gpus.json` — GPU catalog (VRAM, bandwidth, TFLOPS, price, TDP).

All numbers are first-order and editable; calibrate against real benchmarks in
`tests/` as you collect them.

## Scope / caveats

This is an analytical estimator, not a profiler. It ignores kernel-level effects,
speculative decoding, chunked prefill scheduling, PCIe vs NVLink specifics, and
prefix caching. Treat outputs as planning-grade (±20–30%), and calibrate the
efficiency knobs (`mfu`, `mbu`, `tp_efficiency`) against measured data.
