"""LLM hardware capacity-planning engine."""
from .specs import ModelSpec, GPUSpec, Workload, QUANT_BYTES
from .catalog import load_models, load_gpus, get_model, get_gpu
from .memory import estimate_memory, MemoryBreakdown
from .performance import estimate_performance, PerfResult
from .estimator import (
    plan, PlanResult, min_gpus_to_fit, recommend_gpus, Recommendation,
    solve_min_gpus_for_throughput, sweep,
)
from .calibration import calibrate, load_calibration, write_calibration

__all__ = [
    "ModelSpec", "GPUSpec", "Workload", "QUANT_BYTES",
    "load_models", "load_gpus", "get_model", "get_gpu",
    "estimate_memory", "MemoryBreakdown",
    "estimate_performance", "PerfResult",
    "plan", "PlanResult", "min_gpus_to_fit", "recommend_gpus", "Recommendation",
    "solve_min_gpus_for_throughput", "sweep",
    "calibrate", "load_calibration", "write_calibration",
]
