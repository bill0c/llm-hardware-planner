"""Orchestration + solver.

`plan()` is the forward path: model + GPU + workload -> min GPUs to fit +
memory breakdown + performance. `min_gpus_to_fit` and `sweep` support the two
diagnostic questions the dashboard asks:

  * change a PARAMETER (quant / context / batch) -> how does the config move?
  * change a PERFORMANCE target (tokens/s, TTFT)  -> what config satisfies it?
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional

from .specs import ModelSpec, GPUSpec, Workload
from .memory import estimate_memory, MemoryBreakdown
from .performance import estimate_performance, PerfResult


@dataclass
class PlanResult:
    model: str
    gpu: str
    scenario: str
    weight_quant: str
    kv_quant: str
    context_len: int
    batch_size: int
    n_gpus: int
    fits: bool
    memory: MemoryBreakdown
    per_gpu_used_gb: float
    perf: PerfResult
    est_cost_usd: float
    est_power_w: float

    def as_dict(self) -> dict:
        return {
            "model": self.model,
            "gpu": self.gpu,
            "scenario": self.scenario,
            "weight_quant": self.weight_quant,
            "kv_quant": self.kv_quant,
            "context_len": self.context_len,
            "batch_size": self.batch_size,
            "n_gpus": self.n_gpus,
            "fits": self.fits,
            "memory": self.memory.as_dict(),
            "per_gpu_used_gb": round(self.per_gpu_used_gb, 2),
            "perf": self.perf.as_dict(),
            "est_cost_usd": round(self.est_cost_usd, 0),
            "est_power_w": round(self.est_power_w, 0),
        }


def min_gpus_to_fit(model: ModelSpec, gpu: GPUSpec, wl: Workload,
                    usable_frac: float = 0.92, max_gpus: int = 64) -> Optional[int]:
    """Smallest GPU count whose combined usable VRAM holds the footprint.

    usable_frac reserves headroom vendors/runtimes can't allocate (~92%).
    Returns None if it never fits within max_gpus.
    """
    total_needed = estimate_memory(model, wl).total_gb
    per_gpu_usable = gpu.vram_gb * usable_frac
    for n in range(1, max_gpus + 1):
        if per_gpu_usable * n >= total_needed:
            return n
    return None


def plan(model: ModelSpec, gpu: GPUSpec, wl: Workload,
         n_gpus: Optional[int] = None, usable_frac: float = 0.92) -> PlanResult:
    mem = estimate_memory(model, wl)
    if n_gpus is None:
        n_gpus = min_gpus_to_fit(model, gpu, wl, usable_frac) or 0
    fits = n_gpus > 0 and gpu.vram_gb * usable_frac * n_gpus >= mem.total_gb
    n_eff = max(n_gpus, 1)
    perf = estimate_performance(model, gpu, wl, n_eff)
    return PlanResult(
        model=model.name,
        gpu=gpu.name,
        scenario=wl.scenario,
        weight_quant=wl.weight_quant,
        kv_quant=wl.kv_quant,
        context_len=wl.context_len,
        batch_size=wl.batch_size,
        n_gpus=n_gpus,
        fits=fits,
        memory=mem,
        per_gpu_used_gb=mem.total_gb / n_eff,
        perf=perf,
        est_cost_usd=gpu.price_usd * n_gpus,
        est_power_w=gpu.tdp_w * n_gpus,
    )


def solve_min_gpus_for_throughput(
    model: ModelSpec, gpu: GPUSpec, wl: Workload,
    target_tokens_per_s_per_user: float, max_gpus: int = 64,
    usable_frac: float = 0.92,
) -> Optional[PlanResult]:
    """Reverse query: fewest GPUs that both FIT and hit a per-user decode SLA."""
    floor = min_gpus_to_fit(model, gpu, wl, usable_frac, max_gpus) or 1
    for n in range(floor, max_gpus + 1):
        perf = estimate_performance(model, gpu, wl, n)
        if perf.decode_tokens_per_s_per_user >= target_tokens_per_s_per_user:
            return plan(model, gpu, wl, n_gpus=n, usable_frac=usable_frac)
    return None


@dataclass
class Recommendation:
    gpu_id: str
    gpu_name: str
    n_gpus: int
    meets: bool
    reason: str
    per_user_tps: float
    aggregate_tps: float
    ttft_ms: float
    total_gb: float
    cost_usd: float
    power_w: float

    def as_dict(self) -> dict:
        return {
            "gpu_id": self.gpu_id, "gpu_name": self.gpu_name, "n_gpus": self.n_gpus,
            "meets": self.meets, "reason": self.reason,
            "per_user_tps": round(self.per_user_tps, 1),
            "aggregate_tps": round(self.aggregate_tps, 0),
            "ttft_ms": round(self.ttft_ms, 0),
            "total_gb": round(self.total_gb, 1),
            "cost_usd": round(self.cost_usd, 0),
            "power_w": round(self.power_w, 0),
        }


def recommend_gpus(
    model: ModelSpec, gpus: List[GPUSpec], wl: Workload,
    target_user_tps: float = 0.0, max_ttft_ms: Optional[float] = None,
    min_aggregate_tps: Optional[float] = None,
    max_gpus: int = 64, usable_frac: float = 0.92,
) -> List[Recommendation]:
    """For each GPU type, find the fewest GPUs that FIT and meet the SLA, then
    rank by hardware cost (cheapest first). GPUs that can't meet the SLA within
    max_gpus are still returned (meets=False) so the UI can show why."""
    out: List[Recommendation] = []
    for g in gpus:
        floor = min_gpus_to_fit(model, g, wl, usable_frac, max_gpus)
        chosen = None
        reason = "fits & meets SLA"
        if floor is None:
            reason = "won't fit in budget"
        else:
            for n in range(floor, max_gpus + 1):
                perf = estimate_performance(model, g, wl, n)
                ok = perf.decode_tokens_per_s_per_user >= target_user_tps
                if max_ttft_ms is not None and perf.ttft_s * 1000 > max_ttft_ms:
                    ok = False
                if min_aggregate_tps is not None and perf.decode_tokens_per_s_aggregate < min_aggregate_tps:
                    ok = False
                if ok:
                    chosen = n
                    break
            if chosen is None:
                reason = "SLA unreachable in budget"
        n_use = chosen if chosen else (floor if floor else max_gpus)
        p = plan(model, g, wl, n_gpus=n_use, usable_frac=usable_frac)
        out.append(Recommendation(
            gpu_id=g.id, gpu_name=g.name, n_gpus=n_use, meets=chosen is not None,
            reason=reason, per_user_tps=p.perf.decode_tokens_per_s_per_user,
            aggregate_tps=p.perf.decode_tokens_per_s_aggregate,
            ttft_ms=p.perf.ttft_s * 1000, total_gb=p.memory.total_gb,
            cost_usd=p.est_cost_usd, power_w=p.est_power_w,
        ))
    # meeting configs first, cheapest first; non-meeting after, also by cost
    out.sort(key=lambda r: (not r.meets, r.cost_usd))
    return out


def sweep(model: ModelSpec, gpu: GPUSpec, base: Workload,
          knob: str, values: List, usable_frac: float = 0.92) -> List[PlanResult]:
    """Sensitivity analysis: vary one Workload field across `values`."""
    results = []
    for v in values:
        wl = Workload(**{**base.__dict__})
        setattr(wl, knob, v)
        results.append(plan(model, gpu, wl, usable_frac=usable_frac))
    return results
