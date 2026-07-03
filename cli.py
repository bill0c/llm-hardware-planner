#!/usr/bin/env python3
"""LLM hardware planner CLI.

Examples
--------
  # forward: what does it take to serve Llama 3.1 70B on H100s?
  python cli.py plan --model llama31-70b --gpu h100_80g_sxm --scenario serving

  # local single-card check with 4-bit quant
  python cli.py plan --model llama31-8b --gpu rtx4090_24g --scenario local

  # parameter sweep: how does context length move the footprint?
  python cli.py sweep --model llama31-8b --gpu a100_80g_sxm --knob context_len \
      --values 4096,16384,65536,131072

  # reverse: fewest H100s to hit 40 tok/s/user on Qwen2.5 72B
  python cli.py solve --model qwen25-72b --gpu h100_80g_sxm --target-tps 40

  python cli.py list        # show available models & GPUs
"""
from __future__ import annotations

import argparse
import json

from engine import load_models, load_gpus, get_model, get_gpu
from engine.specs import Workload
from engine.estimator import plan, sweep, solve_min_gpus_for_throughput, recommend_gpus
from engine.calibration import calibrate as run_calibrate, write_calibration


def _workload(args) -> Workload:
    return Workload.preset(
        args.scenario,
        weight_quant=getattr(args, "weight_quant", None),
        kv_quant=getattr(args, "kv_quant", None),
        context_len=getattr(args, "context", None),
        prompt_len=getattr(args, "prompt", None),
        batch_size=getattr(args, "batch", None),
    )


def cmd_list(_):
    models, gpus = load_models(), load_gpus()
    print("Models:")
    for m in models.values():
        tag = "MoE" if m.moe else "dense"
        print(f"  {m.id:16s} {m.name:28s} {m.params_total_b:>6.1f}B total / "
              f"{m.params_active_b:>5.1f}B active  [{tag}]")
    print("\nGPUs:")
    for g in gpus.values():
        print(f"  {g.id:16s} {g.name:28s} {g.vram_gb:>4.0f}GB  "
              f"{g.mem_bandwidth_gb_s:>5.0f}GB/s  {g.tflops.get('fp16',0):>5.0f}TF(fp16)")


def cmd_plan(args):
    res = plan(get_model(args.model), get_gpu(args.gpu), _workload(args))
    print(json.dumps(res.as_dict(), indent=2))


def cmd_sweep(args):
    model, gpu = get_model(args.model), get_gpu(args.gpu)
    base = _workload(args)
    raw = args.values.split(",")
    values = [int(v) if v.strip().isdigit() else v.strip() for v in raw]
    rows = sweep(model, gpu, base, args.knob, values)
    print(f"Sweeping {args.knob} for {model.name} on {gpu.name} ({base.scenario})\n")
    hdr = f"{args.knob:>12} | {'n_gpu':>5} | {'total_GB':>9} | {'kv_GB':>7} | " \
          f"{'tok/s/user':>10} | {'agg tok/s':>9} | {'bottleneck':>10} | cost$"
    print(hdr); print("-" * len(hdr))
    for v, r in zip(values, rows):
        p = r.perf
        print(f"{str(v):>12} | {r.n_gpus:>5} | {r.memory.total_gb:>9.1f} | "
              f"{r.memory.kv_cache_gb:>7.1f} | {p.decode_tokens_per_s_per_user:>10.1f} | "
              f"{p.decode_tokens_per_s_aggregate:>9.0f} | {p.decode_bottleneck:>10} | "
              f"{r.est_cost_usd:>,.0f}")


def cmd_solve(args):
    res = solve_min_gpus_for_throughput(
        get_model(args.model), get_gpu(args.gpu), _workload(args),
        target_tokens_per_s_per_user=args.target_tps,
    )
    if res is None:
        print("No configuration within max GPU budget meets the target.")
        return
    print(json.dumps(res.as_dict(), indent=2))


def cmd_recommend(args):
    model = get_model(args.model)
    gpus = list(load_gpus().values())
    if args.gpus:
        wanted = set(args.gpus.split(","))
        gpus = [g for g in gpus if g.id in wanted]
    recs = recommend_gpus(
        model, gpus, _workload(args),
        target_user_tps=args.target_tps,
        max_ttft_ms=args.max_ttft_ms,
        min_aggregate_tps=args.min_agg_tps,
    )
    print(f"Cheapest GPU to serve {model.name} "
          f"@ >= {args.target_tps} tok/s/user"
          + (f", TTFT <= {args.max_ttft_ms}ms" if args.max_ttft_ms else "")
          + (f", agg >= {args.min_agg_tps} tok/s" if args.min_agg_tps else "")
          + f"  (scenario={args.scenario})\n")
    hdr = f"{'':1} {'GPU':28} | {'n':>2} | {'tok/s/u':>7} | {'agg':>6} | " \
          f"{'TTFT':>6} | {'VRAM':>7} | {'cost$':>9} | why"
    print(hdr); print("-" * len(hdr))
    for r in recs:
        mark = "✓" if r.meets else "✗"
        print(f"{mark} {r.gpu_name:28} | {r.n_gpus:>2} | {r.per_user_tps:>7.1f} | "
              f"{r.aggregate_tps:>6.0f} | {r.ttft_ms:>5.0f}m | {r.total_gb:>6.0f}G | "
              f"{r.cost_usd:>9,.0f} | {r.reason}")


def cmd_calibrate(args):
    result = run_calibrate()
    print("Implied efficiency per anchor (from data/benchmarks.json):\n")
    print(f"{'case':34} | {'scenario':8} | {'mbu':>7} | {'mfu':>7}")
    print("-" * 66)
    for i in result["implied"]:
        print(f"{i.case:34} | {i.scenario:8} | "
              f"{('%.3f' % i.mbu) if i.mbu else '   —':>7} | "
              f"{('%.3f' % i.mfu) if i.mfu else '   —':>7}")
    print("\nRecommended (median per scenario):")
    print(json.dumps(result["recommended"], indent=2))
    if args.write:
        p = write_calibration(result["recommended"])
        print(f"\nwrote {p} — engine & dashboard will now use these knobs.")
    else:
        print("\n(dry run; pass --write to save to data/calibration.json)")


def build_parser():
    p = argparse.ArgumentParser(description="LLM hardware capacity planner")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--model", required=True)
        sp.add_argument("--gpu", required=True)
        sp.add_argument("--scenario", default="serving", choices=["serving", "local"])
        sp.add_argument("--weight-quant", dest="weight_quant")
        sp.add_argument("--kv-quant", dest="kv_quant")
        sp.add_argument("--context", type=int)
        sp.add_argument("--prompt", type=int)
        sp.add_argument("--batch", type=int)

    sp = sub.add_parser("list"); sp.set_defaults(func=cmd_list)
    sp = sub.add_parser("plan"); common(sp); sp.set_defaults(func=cmd_plan)
    sp = sub.add_parser("sweep"); common(sp)
    sp.add_argument("--knob", required=True,
                    help="Workload field to vary, e.g. context_len / batch_size")
    sp.add_argument("--values", required=True, help="comma-separated values")
    sp.set_defaults(func=cmd_sweep)
    sp = sub.add_parser("solve"); common(sp)
    sp.add_argument("--target-tps", type=float, required=True,
                    help="target decode tokens/s per user")
    sp.set_defaults(func=cmd_solve)

    sp = sub.add_parser("recommend",
                        help="rank GPUs by cost to meet an SLA for one model")
    sp.add_argument("--model", required=True)
    sp.add_argument("--scenario", default="serving", choices=["serving", "local"])
    sp.add_argument("--weight-quant", dest="weight_quant")
    sp.add_argument("--kv-quant", dest="kv_quant")
    sp.add_argument("--context", type=int)
    sp.add_argument("--prompt", type=int)
    sp.add_argument("--batch", type=int)
    sp.add_argument("--target-tps", type=float, default=0.0,
                    help="min decode tokens/s per user")
    sp.add_argument("--max-ttft-ms", type=float, help="max acceptable TTFT (ms)")
    sp.add_argument("--min-agg-tps", type=float, help="min aggregate tokens/s")
    sp.add_argument("--gpus", help="comma-separated GPU ids to restrict to")
    sp.set_defaults(func=cmd_recommend)

    sp = sub.add_parser("calibrate",
                        help="back-solve mbu/mfu from data/benchmarks.json")
    sp.add_argument("--write", action="store_true",
                    help="save recommendations to data/calibration.json")
    sp.set_defaults(func=cmd_calibrate)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
