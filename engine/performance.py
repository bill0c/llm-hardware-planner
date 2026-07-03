"""Roofline performance model.

Two regimes, because LLM inference has two very different phases:

  PREFILL  (process the prompt) -> COMPUTE-bound.
      FLOPs ~= 2 * active_params * prompt_len
      ttft_s = FLOPs / (aggregate_tflops * mfu)

  DECODE   (generate tokens, one at a time) -> MEMORY-BANDWIDTH-bound.
      Per decode step the GPU must read the (active) weights once for the whole
      batch, plus each sequence's KV cache. With batch B:
          bytes/step = active_weight_bytes + B * kv_bytes_per_seq
          step_time  = bytes/step / (aggregate_bandwidth * mbu)
          aggregate_tokens_per_s = B / step_time
          per_user_tokens_per_s  = aggregate / B

This is why raising throughput often calls for higher-BANDWIDTH GPUs
(H200/MI300X) rather than higher-FLOPS ones. The model surfaces which roof
you are under via `decode_bottleneck`.
"""
from __future__ import annotations

from dataclasses import dataclass

from .specs import ModelSpec, GPUSpec, Workload, QUANT_BYTES

TFLOP = 1e12


@dataclass
class PerfResult:
    n_gpus: int
    aggregate_tflops: float
    aggregate_bandwidth_gb_s: float
    ttft_s: float                     # time to first token (prefill)
    decode_tokens_per_s_per_user: float
    decode_tokens_per_s_aggregate: float
    decode_bottleneck: str            # "weights" | "kv" (what dominates bytes/step)

    def as_dict(self) -> dict:
        return {
            "n_gpus": self.n_gpus,
            "aggregate_tflops": round(self.aggregate_tflops, 1),
            "aggregate_bandwidth_gb_s": round(self.aggregate_bandwidth_gb_s, 1),
            "ttft_s": round(self.ttft_s, 3),
            "decode_tokens_per_s_per_user": round(self.decode_tokens_per_s_per_user, 1),
            "decode_tokens_per_s_aggregate": round(self.decode_tokens_per_s_aggregate, 1),
            "decode_bottleneck": self.decode_bottleneck,
        }


def _scaled(per_gpu: float, n_gpus: int, tp_eff: float) -> float:
    """Tensor-parallel scaling with diminishing returns: 1 + (n-1)*eff."""
    if n_gpus <= 1:
        return per_gpu
    return per_gpu * (1.0 + (n_gpus - 1) * tp_eff)


def estimate_performance(model: ModelSpec, gpu: GPUSpec, wl: Workload, n_gpus: int) -> PerfResult:
    agg_tflops = _scaled(gpu.compute_tflops(wl.weight_quant), n_gpus, wl.tp_efficiency)
    agg_bw = _scaled(gpu.mem_bandwidth_gb_s, n_gpus, wl.tp_efficiency)

    # ---- prefill / TTFT (compute-bound) ----
    prefill_flops = 2.0 * (model.params_active_b * 1e9) * wl.prompt_len
    usable_flops = agg_tflops * TFLOP * wl.mfu
    ttft = prefill_flops / usable_flops if usable_flops > 0 else float("inf")

    # ---- decode (bandwidth-bound) ----
    active_weight_bytes = (model.params_active_b * 1e9) * QUANT_BYTES[wl.weight_quant]
    kv_bytes_per_seq = model.kv_bytes_per_token(QUANT_BYTES[wl.kv_quant]) * wl.context_len
    bytes_per_step = active_weight_bytes + wl.batch_size * kv_bytes_per_seq
    usable_bw = agg_bw * 1e9 * wl.mbu
    step_time = bytes_per_step / usable_bw if usable_bw > 0 else float("inf")
    agg_tok_s = wl.batch_size / step_time if step_time > 0 else 0.0
    per_user_tok_s = agg_tok_s / wl.batch_size if wl.batch_size else 0.0

    kv_total = wl.batch_size * kv_bytes_per_seq
    bottleneck = "kv" if kv_total > active_weight_bytes else "weights"

    return PerfResult(
        n_gpus=n_gpus,
        aggregate_tflops=agg_tflops,
        aggregate_bandwidth_gb_s=agg_bw,
        ttft_s=ttft,
        decode_tokens_per_s_per_user=per_user_tok_s,
        decode_tokens_per_s_aggregate=agg_tok_s,
        decode_bottleneck=bottleneck,
    )
