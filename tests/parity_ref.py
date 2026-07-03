"""Emit Python-engine results for a set of cases, as JSON, for JS parity check."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine import get_model, get_gpu, load_gpus
from engine.specs import Workload
from engine.estimator import plan, recommend_gpus

CASES = [
    ("llama31-70b", "h100_80g_sxm", "serving", {}),
    ("llama31-8b",  "rtx4090_24g",  "local",   {}),
    ("deepseek-v3", "b200_192g_sxm","serving", {"context_len": 8192}),
    ("command-r-35b","h200_141g_sxm","serving",{"context_len": 16384, "batch_size": 8}),
    ("gemma2-9b",   "l40s_48g",     "serving", {}),
]
out = []
for mid, gid, sc, ov in CASES:
    wl = Workload.preset(sc, **ov)
    p = plan(get_model(mid), get_gpu(gid), wl)
    out.append({
        "case": f"{mid}/{gid}/{sc}",
        "total_gb": round(p.memory.total_gb, 3),
        "kv_gb": round(p.memory.kv_cache_gb, 3),
        "n_gpus": p.n_gpus,
        "per_user": round(p.perf.decode_tokens_per_s_per_user, 3),
        "agg": round(p.perf.decode_tokens_per_s_aggregate, 2),
        "ttft_ms": round(p.perf.ttft_s * 1000, 3),
        "bottleneck": p.perf.decode_bottleneck,
    })
# recommender parity (Llama3.1-70B, serving, >=30 tok/s/user, no calibration)
wl = Workload.preset("serving", use_calibration=False)
recs = recommend_gpus(get_model("llama31-70b"), list(load_gpus().values()), wl,
                      target_user_tps=30)
rec_out = [{"gpu_id": r.gpu_id, "n": r.n_gpus, "meets": r.meets,
            "per_user": round(r.per_user_tps, 1), "cost": round(r.cost_usd)} for r in recs]

print(json.dumps({"plan": out, "recommend": rec_out}, indent=2))
