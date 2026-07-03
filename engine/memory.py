"""Memory estimator.

Total VRAM = weights + KV cache + activations/overhead + fixed floor.

  weights   = total_params * bytes_per_weight              (MoE: all experts resident)
  kv_cache  = kv_bytes_per_token * context_len * batch     (GQA/MQA/MLA aware)
  overhead  = overhead_fraction * (weights + kv) + fixed_overhead_gb

All figures returned in GB (1 GB = 1e9 bytes, matching how vendors quote VRAM).
"""
from __future__ import annotations

from dataclasses import dataclass

from .specs import ModelSpec, Workload, QUANT_BYTES

GB = 1e9


@dataclass
class MemoryBreakdown:
    weights_gb: float
    kv_cache_gb: float
    overhead_gb: float
    total_gb: float

    def as_dict(self) -> dict:
        return {
            "weights_gb": round(self.weights_gb, 2),
            "kv_cache_gb": round(self.kv_cache_gb, 2),
            "overhead_gb": round(self.overhead_gb, 2),
            "total_gb": round(self.total_gb, 2),
        }


def weights_gb(model: ModelSpec, weight_quant: str) -> float:
    bpw = QUANT_BYTES[weight_quant]
    return (model.params_total_b * 1e9) * bpw / GB


def kv_cache_gb(model: ModelSpec, wl: Workload) -> float:
    kv_bytes = model.kv_bytes_per_token(QUANT_BYTES[wl.kv_quant])
    return kv_bytes * wl.context_len * wl.batch_size / GB


def estimate_memory(model: ModelSpec, wl: Workload) -> MemoryBreakdown:
    w = weights_gb(model, wl.weight_quant)
    kv = kv_cache_gb(model, wl)
    overhead = wl.overhead_fraction * (w + kv) + wl.fixed_overhead_gb
    return MemoryBreakdown(
        weights_gb=w,
        kv_cache_gb=kv,
        overhead_gb=overhead,
        total_gb=w + kv + overhead,
    )
