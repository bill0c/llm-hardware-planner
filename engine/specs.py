"""Core data structures: model architecture, GPU, and workload/config knobs.

Everything downstream (memory, performance, solver) reads from these plain
dataclasses so the formulas stay pure and unit-testable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# Bytes per stored weight element, by quantization scheme.
# Sub-byte schemes carry a small overhead (scales/zero-points) in practice;
# these are the nominal payload sizes used for a first-order estimate.
QUANT_BYTES = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}

# Which GPU tflops entry a given weight quant maps to for compute.
QUANT_TO_TFLOPS = {
    "fp32": "fp16",
    "fp16": "fp16",
    "bf16": "bf16",
    "fp8": "fp8",
    "int8": "int8",
    "int4": "int4",
}


@dataclass
class ModelSpec:
    id: str
    name: str
    params_total_b: float          # billions; must fit in VRAM
    params_active_b: float         # billions; drives compute & decode bandwidth (== total unless MoE)
    n_layers: int
    hidden: int
    n_heads: int
    n_kv_heads: int
    intermediate: int = 0
    vocab: int = 0
    max_context: int = 8192
    moe: bool = False
    head_dim: Optional[int] = None
    kv_bytes_per_token_override: Optional[float] = None  # e.g. MLA
    kv_override_note: str = ""

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden // self.n_heads

    def kv_bytes_per_token(self, kv_dtype_bytes: float) -> float:
        """Bytes of KV cache consumed per generated/prompt token, whole model.

        Standard (GQA/MHA/MQA): 2 (K+V) * layers * kv_heads * head_dim * dtype.
        Override path (e.g. MLA) scales the fp16 override by dtype ratio.
        """
        if self.kv_bytes_per_token_override is not None:
            return self.kv_bytes_per_token_override * (kv_dtype_bytes / 2.0)
        return 2.0 * self.n_layers * self.n_kv_heads * self.head_dim * kv_dtype_bytes


@dataclass
class GPUSpec:
    id: str
    name: str
    vram_gb: float
    mem_bandwidth_gb_s: float
    tflops: dict                   # {"fp16": .., "bf16": .., "fp8": .., "int8": .., "int4": ..}
    tdp_w: float = 0.0
    price_usd: float = 0.0
    nvlink: bool = False

    def compute_tflops(self, weight_quant: str) -> float:
        key = QUANT_TO_TFLOPS.get(weight_quant, "fp16")
        return self.tflops.get(key, self.tflops.get("fp16", 0.0))


@dataclass
class Workload:
    """The tunable knobs. Two presets ('serving' / 'local') set the defaults;
    every field can still be overridden explicitly."""
    scenario: str = "serving"          # "serving" | "local"
    weight_quant: str = "fp16"         # weight storage precision
    kv_quant: str = "fp16"             # KV cache precision (fp16/fp8/int8)
    context_len: int = 4096            # tokens held in KV per sequence (prompt+gen)
    prompt_len: int = 1024             # prompt tokens (for prefill / TTFT)
    batch_size: int = 1                # concurrent sequences in flight
    # efficiency knobs
    mfu: float = 0.45                  # model FLOPs utilization for prefill (compute-bound)
    mbu: float = 0.75                  # memory-bandwidth utilization for decode
    tp_efficiency: float = 0.92        # per-extra-GPU scaling under tensor parallel
    overhead_fraction: float = 0.10    # activations + fragmentation, as frac of (weights+kv)
    fixed_overhead_gb: float = 1.5     # CUDA context / framework floor

    @staticmethod
    def preset(scenario: str, use_calibration: bool = True, **overrides) -> "Workload":
        if scenario == "local":
            base = Workload(
                scenario="local",
                weight_quant="int4",
                kv_quant="fp16",
                context_len=4096,
                prompt_len=512,
                batch_size=1,
                mfu=0.30,             # local runtimes (llama.cpp/Ollama) are less optimized
                mbu=0.65,
                tp_efficiency=0.85,
                overhead_fraction=0.08,
                fixed_overhead_gb=1.0,
            )
        else:  # serving
            base = Workload(
                scenario="serving",
                weight_quant="fp16",
                kv_quant="fp16",
                context_len=4096,
                prompt_len=1024,
                batch_size=32,
                mfu=0.45,
                mbu=0.75,
                tp_efficiency=0.92,
                overhead_fraction=0.12,
                fixed_overhead_gb=2.0,
            )
        # Apply measured calibration (mfu/mbu/tp_efficiency) if available, before
        # explicit overrides so the caller can still win. Imported lazily to keep
        # specs.py dependency-free when calibration isn't used.
        if use_calibration:
            try:
                from .calibration import load_calibration
                cal = load_calibration().get(scenario, {})
                for k in ("mfu", "mbu", "tp_efficiency"):
                    if k in cal:
                        setattr(base, k, cal[k])
            except Exception:
                pass

        for k, v in overrides.items():
            if v is None:
                continue
            if not hasattr(base, k):
                raise TypeError(
                    f"unknown Workload override '{k}'. valid fields: "
                    f"{', '.join(base.__dict__)}"
                )
            setattr(base, k, v)
        return base
