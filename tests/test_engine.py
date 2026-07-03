"""Sanity + calibration tests. Values check order-of-magnitude against known
real-world deployments, not exact vendor numbers."""
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import get_model, get_gpu, load_gpus
from engine.specs import Workload, ModelSpec, QUANT_BYTES
from engine.memory import estimate_memory, weights_gb, kv_cache_gb
from engine.performance import estimate_performance
from engine.estimator import (
    plan, min_gpus_to_fit, solve_min_gpus_for_throughput, recommend_gpus,
)
from engine.calibration import calibrate, implied_for_row
from engine.catalog import load_models


def test_weights_fp16_matches_2x_params():
    m = get_model("llama31-70b")
    # 70.6B params * 2 bytes = ~141.2 GB
    assert math.isclose(weights_gb(m, "fp16"), 141.2, rel_tol=0.02)


def test_quant_halves_and_quarters():
    m = get_model("llama31-8b")
    fp16 = weights_gb(m, "fp16")
    assert math.isclose(weights_gb(m, "int8"), fp16 / 2, rel_tol=1e-6)
    assert math.isclose(weights_gb(m, "int4"), fp16 / 4, rel_tol=1e-6)


def test_kv_scales_linear_with_context_and_batch():
    m = get_model("llama31-8b")
    wl1 = Workload.preset("serving", context_len=4096, batch_size=1)
    wl2 = Workload.preset("serving", context_len=8192, batch_size=1)
    assert math.isclose(kv_cache_gb(m, wl2), 2 * kv_cache_gb(m, wl1), rel_tol=1e-6)
    wl3 = Workload.preset("serving", context_len=4096, batch_size=4)
    assert math.isclose(kv_cache_gb(m, wl3), 4 * kv_cache_gb(m, wl1), rel_tol=1e-6)


def test_gqa_smaller_kv_than_mha():
    # Llama uses 8 KV heads; a hypothetical MHA twin with 64 KV heads is 8x bigger.
    m = get_model("llama31-70b")
    mha = ModelSpec(**{**m.__dict__, "n_kv_heads": m.n_heads})
    wl = Workload.preset("serving")
    assert kv_cache_gb(mha, wl) > 5 * kv_cache_gb(m, wl)


def test_8b_fits_single_4090_at_int4():
    m, g = get_model("llama31-8b"), get_gpu("rtx4090_24g")
    wl = Workload.preset("local")  # int4
    assert min_gpus_to_fit(m, g, wl) == 1


def test_70b_fp16_needs_multiple_80gb_gpus():
    m, g = get_model("llama31-70b"), get_gpu("h100_80g_sxm")
    wl = Workload.preset("serving")  # fp16 -> ~141GB weights alone
    n = min_gpus_to_fit(m, g, wl)
    assert n is not None and n >= 2


def test_405b_does_not_fit_one_gpu():
    m, g = get_model("llama31-405b"), get_gpu("h200_141g_sxm")
    wl = Workload.preset("serving")
    assert min_gpus_to_fit(m, g, wl) > 1


def test_decode_is_bandwidth_bound_order_of_magnitude():
    # Llama 8B fp16 on A100: ~2 bytes*8e9 = 16GB read/token; 2039GB/s*mbu.
    # Expect tens of tok/s/user at batch 1 — not thousands.
    m, g = get_model("llama31-8b"), get_gpu("a100_80g_sxm")
    wl = Workload.preset("serving", batch_size=1, weight_quant="fp16")
    perf = estimate_performance(m, g, wl, 1)
    assert 30 < perf.decode_tokens_per_s_per_user < 200


def test_batching_raises_aggregate_lowers_per_user():
    m, g = get_model("llama31-8b"), get_gpu("h100_80g_sxm")
    b1 = estimate_performance(m, g, Workload.preset("serving", batch_size=1), 1)
    b32 = estimate_performance(m, g, Workload.preset("serving", batch_size=32), 1)
    assert b32.decode_tokens_per_s_aggregate > b1.decode_tokens_per_s_aggregate
    assert b32.decode_tokens_per_s_per_user < b1.decode_tokens_per_s_per_user


def test_moe_weights_use_total_but_decode_uses_active():
    m = get_model("mixtral-8x7b")
    # weights sized by total 46.7B, not active 12.9B
    assert weights_gb(m, "fp16") > 90
    # decode bandwidth uses active params -> faster than a 46B dense would be
    g = get_gpu("h100_80g_sxm")
    perf = estimate_performance(m, g, Workload.preset("serving", batch_size=1), 2)
    assert perf.decode_tokens_per_s_per_user > 20


def test_mla_override_keeps_kv_small():
    m = get_model("deepseek-v3")
    wl = Workload.preset("serving", context_len=8192, batch_size=1)
    # MLA override ~1152 bytes/token -> KV stays tiny vs 671B weights
    assert kv_cache_gb(m, wl) < 0.1


def test_solver_finds_config_or_none():
    m, g = get_model("qwen25-72b"), get_gpu("h100_80g_sxm")
    wl = Workload.preset("serving", batch_size=1)
    res = solve_min_gpus_for_throughput(m, g, wl, target_tokens_per_s_per_user=10)
    assert res is not None and res.fits


def test_higher_throughput_target_needs_at_least_as_many_gpus():
    m, g = get_model("qwen25-72b"), get_gpu("h100_80g_sxm")
    wl = Workload.preset("serving", batch_size=1)
    low = solve_min_gpus_for_throughput(m, g, wl, 10)
    high = solve_min_gpus_for_throughput(m, g, wl, 30)
    assert high.n_gpus >= low.n_gpus


# ---------- SLA recommender ----------

def test_recommend_ranks_meeting_configs_by_cost():
    m = get_model("llama31-70b")
    gpus = list(load_gpus().values())
    wl = Workload.preset("serving", use_calibration=False)
    recs = recommend_gpus(m, gpus, wl, target_user_tps=30)
    meeting = [r for r in recs if r.meets]
    assert meeting, "at least one GPU should meet a modest SLA"
    # cheapest meeting option comes first and is sorted ascending by cost
    costs = [r.cost_usd for r in meeting]
    assert costs == sorted(costs)
    # non-meeting configs, if any, are ranked after all meeting ones
    seen_fail = False
    for r in recs:
        if not r.meets:
            seen_fail = True
        elif seen_fail:
            assert False, "a meeting config appeared after a non-meeting one"


def test_recommend_every_meeting_config_hits_target():
    m = get_model("qwen25-32b")
    gpus = list(load_gpus().values())
    wl = Workload.preset("serving", use_calibration=False, batch_size=1)
    recs = recommend_gpus(m, gpus, wl, target_user_tps=25)
    for r in recs:
        if r.meets:
            assert r.per_user_tps >= 25 - 1e-6


def test_recommend_ttft_constraint_can_exclude():
    m = get_model("llama31-405b")
    gpus = list(load_gpus().values())
    wl = Workload.preset("serving", use_calibration=False)
    loose = recommend_gpus(m, gpus, wl, target_user_tps=10)
    tight = recommend_gpus(m, gpus, wl, target_user_tps=10, max_ttft_ms=50)
    assert sum(r.meets for r in tight) <= sum(r.meets for r in loose)


# ---------- calibration ----------

def test_calibration_backsolves_positive_knobs():
    res = calibrate()
    rec = res["recommended"]
    assert rec, "seed benchmarks should yield recommendations"
    for scen, knobs in rec.items():
        if "mbu" in knobs:
            assert 0 < knobs["mbu"] <= 0.98
        if "mfu" in knobs:
            assert 0 < knobs["mfu"] <= 0.95


def test_implied_mbu_recovers_injected_efficiency():
    # If we synthesize a measurement AT a known mbu, calibration recovers it.
    models, gpus = load_models(), load_gpus()
    m, g = models["llama31-8b"], gpus["h100_80g_sxm"]
    wl = Workload(scenario="serving", context_len=4096, prompt_len=1024,
                  batch_size=1, mfu=1.0, mbu=1.0)
    unit = estimate_performance(m, g, wl, 1)
    row = {"model": "llama31-8b", "gpu": "h100_80g_sxm", "scenario": "serving",
           "n_gpus": 1, "weight_quant": "fp16", "kv_quant": "fp16",
           "context_len": 4096, "prompt_len": 1024, "batch_size": 1,
           "decode_tps_aggregate": unit.decode_tokens_per_s_aggregate * 0.6}
    imp = implied_for_row(row, models, gpus)
    assert abs(imp.mbu - 0.6) < 1e-6


def test_preset_without_calibration_uses_defaults():
    wl = Workload.preset("serving", use_calibration=False)
    assert wl.mbu == 0.75 and wl.mfu == 0.45
