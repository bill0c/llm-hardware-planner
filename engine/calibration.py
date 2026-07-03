"""Calibrate efficiency knobs (mbu / mfu) from measured benchmarks.

The roofline model has two fudge factors that absorb everything it doesn't
simulate at the kernel level:

  * mbu (memory-bandwidth utilization) — sets DECODE throughput. Throughput is
    exactly linear in mbu, so a single measured tok/s back-solves it:
        mbu_implied = measured_agg_tps / agg_tps_at_mbu_1
  * mfu (model-FLOPs utilization) — sets PREFILL / TTFT. TTFT is inversely
    linear in mfu:
        mfu_implied = predicted_flops / (aggregate_flops_per_s * ttft_measured)

`calibrate()` computes the implied value for every anchor row, then recommends a
per-scenario knob (median of the anchors) and writes data/calibration.json, which
Workload.preset() and the dashboard build then pick up automatically.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .specs import ModelSpec, GPUSpec, Workload, QUANT_BYTES, QUANT_TO_TFLOPS
from .catalog import load_models, load_gpus, DATA_DIR
from .performance import estimate_performance

CALIB_PATH = DATA_DIR / "calibration.json"


def load_benchmarks(path: Path | str | None = None) -> List[dict]:
    p = Path(path) if path else DATA_DIR / "benchmarks.json"
    if not p.exists():
        return []
    return json.loads(p.read_text()).get("benchmarks", [])


def _workload_from_row(row: dict) -> Workload:
    # Build a raw Workload at unit efficiency so we can back-solve the knob.
    return Workload(
        scenario=row.get("scenario", "serving"),
        weight_quant=row.get("weight_quant", "fp16"),
        kv_quant=row.get("kv_quant", "fp16"),
        context_len=row["context_len"],
        prompt_len=row.get("prompt_len", 1024),
        batch_size=row["batch_size"],
        mfu=1.0, mbu=1.0,
    )


@dataclass
class Implied:
    case: str
    scenario: str
    mbu: Optional[float]
    mfu: Optional[float]


def implied_for_row(row: dict, models: Dict[str, ModelSpec], gpus: Dict[str, GPUSpec]) -> Implied:
    m, g = models[row["model"]], gpus[row["gpu"]]
    wl = _workload_from_row(row)
    n = row.get("n_gpus", 1)
    perf1 = estimate_performance(m, g, wl, n)  # at mbu=mfu=1

    mbu = None
    if row.get("decode_tps_aggregate") is not None:
        mbu = row["decode_tps_aggregate"] / perf1.decode_tokens_per_s_aggregate
    elif row.get("decode_tps_per_user") is not None:
        mbu = row["decode_tps_per_user"] / perf1.decode_tokens_per_s_per_user

    mfu = None
    if row.get("ttft_ms") is not None:
        # perf1.ttft_s was computed at mfu=1; actual mfu scales it: ttft = ttft1/mfu
        mfu = perf1.ttft_s / (row["ttft_ms"] / 1000.0)

    return Implied(f"{row['model']}/{row['gpu']}", wl.scenario,
                   round(mbu, 4) if mbu else None,
                   round(mfu, 4) if mfu else None)


def calibrate(bench_path=None, models=None, gpus=None) -> dict:
    models = models or load_models()
    gpus = gpus or load_gpus()
    rows = load_benchmarks(bench_path)
    implied = [implied_for_row(r, models, gpus) for r in rows]

    rec: dict = {}
    for scen in {i.scenario for i in implied}:
        mbus = [i.mbu for i in implied if i.scenario == scen and i.mbu is not None]
        mfus = [i.mfu for i in implied if i.scenario == scen and i.mfu is not None]
        entry = {}
        if mbus:
            entry["mbu"] = round(min(max(statistics.median(mbus), 0.05), 0.98), 4)
        if mfus:
            entry["mfu"] = round(min(max(statistics.median(mfus), 0.05), 0.95), 4)
        if entry:
            rec[scen] = entry
    return {"implied": implied, "recommended": rec}


def write_calibration(recommended: dict, path: Path | str | None = None) -> Path:
    p = Path(path) if path else CALIB_PATH
    p.write_text(json.dumps(recommended, indent=2))
    return p


def load_calibration(path: Path | str | None = None) -> dict:
    p = Path(path) if path else CALIB_PATH
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}
