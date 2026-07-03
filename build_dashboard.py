#!/usr/bin/env python3
"""Build a standalone, single-file interactive dashboard (dashboard.html).

Reads the catalogs from data/*.json (single source of truth) and injects them
into an HTML template whose inline JS engine mirrors engine/*.py exactly.
Run:  python build_dashboard.py   ->   writes dashboard.html
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def load():
    models = [_clean(m) for m in json.loads((DATA / "models.json").read_text())["models"]]
    gpus = [_clean(g) for g in json.loads((DATA / "gpus.json").read_text())["gpus"]]
    calib = {}
    cpath = DATA / "calibration.json"
    if cpath.exists():
        try:
            calib = json.loads(cpath.read_text())
        except Exception:
            calib = {}
    return models, gpus, calib


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM Hardware Planner</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
  :root{
    --bg:#0d1117; --panel:#161b22; --panel2:#1c232d; --border:#2d3542;
    --fg:#e6edf3; --muted:#8b949e; --accent:#3b82f6; --accent2:#22d3ee;
    --good:#22c55e; --warn:#f59e0b; --bad:#ef4444; --kv:#f59e0b; --w:#3b82f6; --oh:#6b7280;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);
    font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;}
  header{padding:18px 24px;border-bottom:1px solid var(--border);display:flex;
    align-items:baseline;gap:14px;flex-wrap:wrap}
  header h1{font-size:18px;margin:0;font-weight:650}
  header .sub{color:var(--muted);font-size:12.5px}
  .wrap{display:grid;grid-template-columns:300px 1fr;gap:0;align-items:start}
  @media(max-width:880px){.wrap{grid-template-columns:1fr}}
  .controls{padding:20px 22px;border-right:1px solid var(--border);position:sticky;top:0}
  .controls label{display:block;font-size:11px;text-transform:uppercase;letter-spacing:.05em;
    color:var(--muted);margin:16px 0 5px}
  select,input[type=number]{width:100%;background:var(--panel2);color:var(--fg);
    border:1px solid var(--border);border-radius:7px;padding:7px 9px;font-size:13px}
  input[type=range]{width:100%;accent-color:var(--accent)}
  .row{display:flex;gap:8px}.row>*{flex:1}
  .seg{display:flex;background:var(--panel2);border:1px solid var(--border);border-radius:8px;overflow:hidden}
  .seg button{flex:1;background:none;border:none;color:var(--muted);padding:8px;cursor:pointer;font-size:12.5px}
  .seg button.on{background:var(--accent);color:#fff}
  .val{color:var(--accent2);font-variant-numeric:tabular-nums}
  main{padding:22px 26px;min-width:0}
  .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px}
  .card{background:var(--panel);border:1px solid var(--border);border-radius:11px;padding:14px 15px}
  .card .k{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.04em}
  .card .v{font-size:22px;font-weight:650;margin-top:4px;font-variant-numeric:tabular-nums}
  .card .u{color:var(--muted);font-size:12px;font-weight:400}
  .badge{display:inline-block;padding:2px 9px;border-radius:20px;font-size:11px;font-weight:600}
  .badge.fit{background:rgba(34,197,94,.15);color:var(--good)}
  .badge.nofit{background:rgba(239,68,68,.15);color:var(--bad)}
  .badge.kv{background:rgba(245,158,11,.15);color:var(--kv)}
  .badge.weights{background:rgba(59,130,246,.16);color:var(--accent)}
  h2{font-size:13px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);
    margin:26px 0 12px;font-weight:600}
  .membar{height:34px;border-radius:8px;overflow:hidden;display:flex;border:1px solid var(--border);background:var(--panel2)}
  .membar div{display:flex;align-items:center;justify-content:center;font-size:11px;color:#fff;white-space:nowrap;overflow:hidden}
  .legend{display:flex;gap:16px;margin-top:8px;color:var(--muted);font-size:12px;flex-wrap:wrap}
  .legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:middle}
  .gpurow{margin-top:6px;color:var(--muted);font-size:12px}
  .panelbox{background:var(--panel);border:1px solid var(--border);border-radius:11px;padding:16px}
  .charts{display:grid;grid-template-columns:1fr 1fr;gap:16px}
  @media(max-width:880px){.charts{grid-template-columns:1fr}}
  canvas{max-width:100%}
  .note{color:var(--muted);font-size:11.5px;margin-top:8px}
  .hint{color:var(--muted);font-size:12px;margin-top:4px}
  a{color:var(--accent2)}
  table.rec{border-collapse:collapse;width:100%;font-size:12.5px}
  table.rec th{text-align:right;color:var(--muted);font-weight:600;padding:6px 8px;
    border-bottom:1px solid var(--border);position:sticky;top:0;background:var(--panel)}
  table.rec th:nth-child(2){text-align:left}
  table.rec td{text-align:right;padding:6px 8px;border-bottom:1px solid #20262f;font-variant-numeric:tabular-nums}
  table.rec td:nth-child(2){text-align:left}
  table.rec tr.win td{background:rgba(34,197,94,.10)}
  table.rec tr.fail td{color:var(--muted);opacity:.7}
  .dot{display:inline-block;width:8px;height:8px;border-radius:50%}
  .dot.y{background:var(--good)}.dot.n{background:var(--bad)}
  .calibtag{font-size:11px;padding:2px 8px;border-radius:20px;background:rgba(34,211,238,.14);color:var(--accent2)}
</style>
</head>
<body>
<header>
  <h1>LLM Hardware Planner</h1>
  <span class="sub">open-model deployment sizing · memory + roofline performance · analytical (~±20–30%)</span>
</header>
<div class="wrap">
  <aside class="controls">
    <label>Model</label>
    <select id="model"></select>
    <div class="hint" id="modelInfo"></div>

    <label>GPU</label>
    <select id="gpu"></select>
    <div class="hint" id="gpuInfo"></div>

    <label>Scenario</label>
    <div class="seg" id="scenario">
      <button data-v="serving" class="on">Serving (vLLM)</button>
      <button data-v="local">Local</button>
    </div>

    <div class="row">
      <div><label>Weight quant</label>
        <select id="wq"><option>fp16</option><option>bf16</option><option>fp8</option><option>int8</option><option>int4</option></select></div>
      <div><label>KV quant</label>
        <select id="kvq"><option>fp16</option><option>fp8</option><option>int8</option></select></div>
    </div>

    <label>Context length: <span class="val" id="ctxV"></span> tokens</label>
    <input type="range" id="ctx" min="8" max="17" step="1">
    <div class="hint">powers of two; capped at model max</div>

    <label>Batch / concurrency: <span class="val" id="batV"></span></label>
    <input type="range" id="bat" min="1" max="256" step="1">

    <label>Prompt length (for TTFT): <span class="val" id="pmtV"></span></label>
    <input type="range" id="pmt" min="128" max="8192" step="128">

    <div class="note">Switching scenario resets quant/context/batch to that preset's defaults; tweak freely after.</div>
  </aside>

  <main>
    <div class="cards" id="cards"></div>

    <h2>Memory footprint (total across all GPUs)</h2>
    <div class="membar" id="membar"></div>
    <div class="legend">
      <span><i style="background:var(--w)"></i>Weights <b id="lw"></b></span>
      <span><i style="background:var(--kv)"></i>KV cache <b id="lkv"></b></span>
      <span><i style="background:var(--oh)"></i>Overhead <b id="loh"></b></span>
      <span class="gpurow" id="gpucap"></span>
    </div>

    <div class="charts">
      <div>
        <h2>Context length → hardware</h2>
        <div class="panelbox"><canvas id="sweepChart" height="220"></canvas></div>
        <div class="note">As context grows, KV cache (not weights) drives GPU count — the dominant force for long-context serving.</div>
      </div>
      <div>
        <h2>Quantization: cost vs throughput (Pareto)</h2>
        <div class="panelbox"><canvas id="paretoChart" height="220"></canvas></div>
        <div class="note">Each point = one weight precision at the current config. Up-and-left is better (more tok/s per dollar).</div>
      </div>
    </div>
    <h2>Cheapest GPU for your SLA <span id="calibTag"></span></h2>
    <div class="row" style="max-width:520px;margin-bottom:14px">
      <div><label>Target decode tok/s / user</label><input type="number" id="slaTps" value="30" min="0" step="1"></div>
      <div><label>Max TTFT (ms) — blank = ignore</label><input type="number" id="slaTtft" placeholder="none" min="0" step="10"></div>
    </div>
    <div class="charts">
      <div class="panelbox" style="overflow:auto;max-height:360px">
        <table class="rec" id="recTable"></table>
      </div>
      <div>
        <div class="panelbox"><canvas id="gpuChart" height="220"></canvas></div>
        <div class="note">Each point = one GPU type at its SLA-minimum count. Green meets the SLA; cheapest green wins. Uses the current model + quant + context + batch above.</div>
      </div>
    </div>

    <div class="note" style="margin-top:18px">
      Analytical roofline estimator — ignores speculative decoding, chunked prefill, prefix caching, interconnect detail.
      Efficiency knobs <code>mfu / mbu / tp_efficiency</code> are calibrated from <code>data/benchmarks.json</code> via
      <code>python cli.py calibrate --write</code>. Catalogs are editable in <code>data/*.json</code>.
    </div>
  </main>
</div>

<script>
const MODELS = /*__MODELS__*/;
const GPUS = /*__GPUS__*/;

const QUANT_BYTES = {fp32:4, fp16:2, bf16:2, fp8:1, int8:1, int4:0.5};
const QUANT_TFLOPS = {fp32:"fp16", fp16:"fp16", bf16:"bf16", fp8:"fp8", int8:"int8", int4:"int4"};
const GB = 1e9, TFLOP = 1e12, USABLE = 0.92, MAX_GPUS = 64;

const PRESETS = {
  serving: {wq:"fp16", kvq:"fp16", ctx:4096, prompt:1024, batch:32, mfu:0.45, mbu:0.75, tp:0.92, ohf:0.12, ohfix:2.0},
  local:   {wq:"int4", kvq:"fp16", ctx:4096, prompt:512,  batch:1,  mfu:0.30, mbu:0.65, tp:0.85, ohf:0.08, ohfix:1.0},
};
// Apply measured calibration (data/calibration.json) if present — mirrors Workload.preset.
const CALIB = /*__CALIB__*/;
for(const s in CALIB){ if(!PRESETS[s]) continue;
  if(CALIB[s].mbu!=null) PRESETS[s].mbu=CALIB[s].mbu;
  if(CALIB[s].mfu!=null) PRESETS[s].mfu=CALIB[s].mfu;
  if(CALIB[s].tp_efficiency!=null) PRESETS[s].tp=CALIB[s].tp_efficiency;
}
const CALIBRATED = Object.keys(CALIB).length>0;

const byId = a => Object.fromEntries(a.map(x=>[x.id,x]));
const M = byId(MODELS), G = byId(GPUS);

function headDim(m){ return m.head_dim || Math.floor(m.hidden/m.n_heads); }
function kvBytesPerToken(m, kvBytes){
  if(m.kv_bytes_per_token_override!=null) return m.kv_bytes_per_token_override*(kvBytes/2);
  return 2*m.n_layers*m.n_kv_heads*headDim(m)*kvBytes;
}
function weightsGb(m, wq){ return m.params_total_b * QUANT_BYTES[wq]; }   // params_b*1e9*bpw/1e9
function kvCacheGb(m, cfg){ return kvBytesPerToken(m, QUANT_BYTES[cfg.kvq]) * cfg.ctx * cfg.batch / GB; }

function memory(m, cfg){
  const w = weightsGb(m,cfg.wq), kv = kvCacheGb(m,cfg);
  const oh = cfg.ohf*(w+kv) + cfg.ohfix;
  return {w, kv, oh, total:w+kv+oh};
}
function minGpus(m, g, cfg){
  const need = memory(m,cfg).total, per = g.vram_gb*USABLE;
  for(let n=1;n<=MAX_GPUS;n++) if(per*n>=need) return n;
  return null;
}
function scaled(x,n,tp){ return n<=1 ? x : x*(1+(n-1)*tp); }
function performance(m, g, cfg, n){
  const tkey = QUANT_TFLOPS[cfg.wq]||"fp16";
  const aggTf = scaled(g.tflops[tkey]||g.tflops.fp16, n, cfg.tp);
  const aggBw = scaled(g.mem_bandwidth_gb_s, n, cfg.tp);
  const prefillFlops = 2*m.params_active_b*1e9*cfg.prompt;
  const ttft = prefillFlops/(aggTf*TFLOP*cfg.mfu);
  const activeW = m.params_active_b*1e9*QUANT_BYTES[cfg.wq];
  const kvPerSeq = kvBytesPerToken(m,QUANT_BYTES[cfg.kvq])*cfg.ctx;
  const bytesStep = activeW + cfg.batch*kvPerSeq;
  const step = bytesStep/(aggBw*GB*cfg.mbu);
  const agg = cfg.batch/step, perUser = agg/cfg.batch;
  return {aggTf, aggBw, ttft, agg, perUser, bottleneck: (cfg.batch*kvPerSeq>activeW)?"kv":"weights"};
}
function plan(m, g, cfg){
  const mem = memory(m,cfg), n = minGpus(m,g,cfg)||0;
  const fits = n>0 && g.vram_gb*USABLE*n>=mem.total;
  const perf = performance(m,g,cfg,Math.max(n,1));
  return {mem, n, fits, perf, cost:g.price_usd*n, power:g.tdp_w*n, perGpu:mem.total/Math.max(n,1)};
}
// SLA recommender — mirrors engine.estimator.recommend_gpus
function recommend(m, cfg, targetTps, maxTtftMs){
  const rows = GPUS.map(g=>{
    const floor = minGpus(m,g,cfg);
    let chosen=null, reason="fits & meets SLA";
    if(floor==null){ reason="won't fit in budget"; }
    else{
      for(let n=floor;n<=MAX_GPUS;n++){
        const perf=performance(m,g,cfg,n);
        let ok = perf.perUser>=targetTps;
        if(maxTtftMs!=null && perf.ttft*1000>maxTtftMs) ok=false;
        if(ok){ chosen=n; break; }
      }
      if(chosen==null) reason="SLA unreachable in budget";
    }
    const n = chosen || floor || MAX_GPUS;
    const perf=performance(m,g,cfg,n), mem=memory(m,cfg);
    return {id:g.id, name:g.name, n, meets:chosen!=null, reason,
      perUser:perf.perUser, agg:perf.agg, ttft:perf.ttft*1000,
      total:mem.total, cost:g.price_usd*n, power:g.tdp_w*n};
  });
  rows.sort((a,b)=>(a.meets===b.meets)?(a.cost-b.cost):(a.meets?-1:1));
  return rows;
}

// ---------- UI state ----------
let cfg = {...PRESETS.serving}, scenario="serving";
const el = id => document.getElementById(id);
let sweepChart, paretoChart;

function initSelectors(){
  el("model").innerHTML = MODELS.map(m=>`<option value="${m.id}">${m.name}</option>`).join("");
  el("gpu").innerHTML   = GPUS.map(g=>`<option value="${g.id}">${g.name}</option>`).join("");
  el("model").value = "llama31-70b";
  el("gpu").value = "h100_80g_sxm";
}
function applyScenario(s){
  scenario=s; cfg={...PRESETS[s]};
  [...el("scenario").children].forEach(b=>b.classList.toggle("on", b.dataset.v===s));
  el("wq").value=cfg.wq; el("kvq").value=cfg.kvq;
  el("ctx").value=Math.round(Math.log2(cfg.ctx));
  el("bat").value=cfg.batch; el("pmt").value=cfg.prompt;
  render();
}
function readControls(){
  cfg.wq=el("wq").value; cfg.kvq=el("kvq").value;
  const m=M[el("model").value];
  let ctx=Math.pow(2, +el("ctx").value);
  ctx=Math.min(ctx, m.max_context); cfg.ctx=ctx;
  cfg.batch=+el("bat").value; cfg.prompt=+el("pmt").value;
}
function fmt(x,d=0){ return x>=1000? x.toLocaleString(undefined,{maximumFractionDigits:d}) : x.toFixed(d); }

function render(){
  readControls();
  const m=M[el("model").value], g=G[el("gpu").value];
  el("ctxV").textContent = cfg.ctx.toLocaleString();
  el("batV").textContent = cfg.batch;
  el("pmtV").textContent = cfg.prompt;
  el("modelInfo").textContent = `${m.params_total_b}B total · ${m.params_active_b}B active · ${m.n_layers}L · ${m.n_kv_heads}/${m.n_heads} KV/attn heads${m.moe?" · MoE":""}${m.kv_bytes_per_token_override?" · MLA":""}`;
  el("gpuInfo").textContent = `${g.vram_gb}GB · ${g.mem_bandwidth_gb_s} GB/s · ${g.tflops.fp16} TF(fp16) · $${g.price_usd.toLocaleString()}`;

  const p = plan(m,g,cfg);
  const fitBadge = p.fits? `<span class="badge fit">fits</span>` : `<span class="badge nofit">needs ${p.n} — over ${MAX_GPUS}?</span>`;
  const bn = p.perf.bottleneck;
  el("cards").innerHTML = [
    `<div class="card"><div class="k">GPUs required</div><div class="v">${p.n||"—"} ${fitBadge}</div><div class="u">${g.name.split(" ").slice(-2,-1)} class</div></div>`,
    `<div class="card"><div class="k">Total VRAM</div><div class="v">${fmt(p.mem.total,0)}<span class="u"> GB</span></div><div class="u">${fmt(p.perGpu,1)} GB / GPU</div></div>`,
    `<div class="card"><div class="k">Decode / user</div><div class="v">${fmt(p.perf.perUser,1)}<span class="u"> tok/s</span></div><div class="u">aggregate ${fmt(p.perf.agg,0)} tok/s</div></div>`,
    `<div class="card"><div class="k">TTFT (prefill)</div><div class="v">${fmt(p.perf.ttft*1000,0)}<span class="u"> ms</span></div><div class="u">prompt ${cfg.prompt} tok</div></div>`,
    `<div class="card"><div class="k">Decode bottleneck</div><div class="v"><span class="badge ${bn}">${bn}</span></div><div class="u">${bn==="kv"?"KV-cache bound":"weight-bandwidth bound"}</div></div>`,
    `<div class="card"><div class="k">Hardware cost</div><div class="v">$${fmt(p.cost,0)}</div><div class="u">${fmt(p.power,0)} W total</div></div>`,
  ].join("");

  // memory bar
  const tot=p.mem.total;
  const seg=(v,c,cls)=>`<div style="width:${(v/tot*100).toFixed(2)}%;background:var(${c})">${v/tot>0.06?cls:""}</div>`;
  el("membar").innerHTML = seg(p.mem.w,"--w","weights")+seg(p.mem.kv,"--kv","KV")+seg(p.mem.oh,"--oh","oh");
  el("lw").textContent=` ${fmt(p.mem.w,1)} GB`; el("lkv").textContent=` ${fmt(p.mem.kv,1)} GB`; el("loh").textContent=` ${fmt(p.mem.oh,1)} GB`;
  el("gpucap").textContent = `${p.n} × ${g.vram_gb}GB × ${USABLE} usable = ${fmt(p.n*g.vram_gb*USABLE,0)} GB available`;

  renderSweep(m,g); renderPareto(m,g); renderRecommend(m);
  el("calibTag").innerHTML = CALIBRATED ? `<span class="calibtag">calibrated knobs</span>` : "";
}

let gpuChart;
function renderRecommend(m){
  const target = +el("slaTps").value || 0;
  const ttl = el("slaTtft").value.trim();
  const maxTtft = ttl==="" ? null : +ttl;
  const rows = recommend(m, cfg, target, maxTtft);
  const firstWin = rows.findIndex(r=>r.meets);
  el("recTable").innerHTML =
    `<thead><tr><th></th><th>GPU</th><th>n</th><th>tok/s/u</th><th>agg</th>
      <th>TTFT</th><th>VRAM</th><th>cost</th></tr></thead><tbody>` +
    rows.map((r,i)=>`<tr class="${!r.meets?'fail':(i===firstWin?'win':'')}">
      <td><span class="dot ${r.meets?'y':'n'}"></span></td>
      <td>${r.name}${i===firstWin?' ★':''}</td>
      <td>${r.n}</td>
      <td>${r.perUser.toFixed(1)}</td>
      <td>${fmt(r.agg,0)}</td>
      <td>${fmt(r.ttft,0)}ms</td>
      <td>${fmt(r.total,0)}G</td>
      <td>$${fmt(r.cost,0)}</td></tr>`).join("") + `</tbody>`;

  const data={datasets:[{
    data: rows.map(r=>({x:r.cost, y:r.perUser})),
    pointRadius: rows.map((r,i)=>i===firstWin?10:6),
    pointBackgroundColor: rows.map(r=>r.meets?"#22c55e":"#6b7280"),
    pointBorderColor:"#0d1117"}]};
  const names = rows.map(r=>`${r.name} · ${r.n}×`);
  const opts={responsive:true, plugins:{legend:{display:false},
      tooltip:{callbacks:{label:c=>`${names[c.dataIndex]} · $${c.parsed.x.toLocaleString()} · ${c.parsed.y.toFixed(0)} tok/s/u`}}},
    scales:{x:{title:{display:true,text:"hardware cost $",color:"#8b949e"},ticks:{color:"#8b949e"},grid:{color:"#222"},beginAtZero:true},
      y:{title:{display:true,text:"tok/s / user",color:"#8b949e"},ticks:{color:"#8b949e"},grid:{color:"#222"},beginAtZero:true}}};
  if(gpuChart){gpuChart.data=data;gpuChart.options=opts;gpuChart.update();}
  else gpuChart=new Chart(el("gpuChart"),{type:"scatter",data,options:opts});
}

function renderSweep(m,g){
  const pts=[4096,8192,16384,32768,65536,131072].filter(c=>c<=m.max_context);
  const gpus=[], kv=[];
  pts.forEach(c=>{ const cc={...cfg,ctx:c}; gpus.push(plan(m,g,cc).n); kv.push(memory(m,cc).kv); });
  const data={labels:pts.map(c=>c>=1024?(c/1024)+"K":c),
    datasets:[
      {label:"GPUs required", data:gpus, yAxisID:"y", borderColor:"#3b82f6", backgroundColor:"#3b82f6", tension:.25},
      {label:"KV cache (GB)", data:kv, yAxisID:"y1", borderColor:"#f59e0b", backgroundColor:"#f59e0b", tension:.25},
    ]};
  const opts={responsive:true, plugins:{legend:{labels:{color:"#8b949e"}}},
    scales:{x:{ticks:{color:"#8b949e"},grid:{color:"#222"}},
      y:{position:"left",title:{display:true,text:"GPUs",color:"#3b82f6"},ticks:{color:"#8b949e"},grid:{color:"#222"},beginAtZero:true},
      y1:{position:"right",title:{display:true,text:"KV GB",color:"#f59e0b"},ticks:{color:"#8b949e"},grid:{drawOnChartArea:false},beginAtZero:true}}};
  if(sweepChart){sweepChart.data=data;sweepChart.options=opts;sweepChart.update();}
  else sweepChart=new Chart(el("sweepChart"),{type:"line",data,options:opts});
}

function renderPareto(m,g){
  const quants=["fp16","fp8","int8","int4"];
  const pts=quants.map(q=>{ const cc={...cfg,wq:q}; const p=plan(m,g,cc);
    return {x:p.cost, y:p.perf.agg, q, n:p.n}; });
  const data={datasets:[{label:"weight precision",
    data:pts.map(p=>({x:p.x,y:p.y})),
    pointRadius:pts.map(p=>p.q===cfg.wq?9:6),
    pointBackgroundColor:pts.map(p=>p.q===cfg.wq?"#22d3ee":"#3b82f6"),
    pointBorderColor:"#0d1117"}]};
  const labels=pts.map(p=>`${p.q} · ${p.n}×GPU`);
  const opts={responsive:true, plugins:{legend:{display:false},
      tooltip:{callbacks:{label:(c)=>`${labels[c.dataIndex]} · $${c.parsed.x.toLocaleString()} · ${Math.round(c.parsed.y)} tok/s`}}},
    scales:{x:{title:{display:true,text:"hardware cost $",color:"#8b949e"},ticks:{color:"#8b949e"},grid:{color:"#222"},beginAtZero:true},
      y:{title:{display:true,text:"aggregate tok/s",color:"#8b949e"},ticks:{color:"#8b949e"},grid:{color:"#222"},beginAtZero:true}}};
  if(paretoChart){paretoChart.data=data;paretoChart.options=opts;paretoChart.update();}
  else paretoChart=new Chart(el("paretoChart"),{type:"scatter",data,options:opts});
  // annotate points with quant text
  drawParetoLabels(pts);
}
let labelPlugin=null;
function drawParetoLabels(pts){/* labels shown via tooltip; keep chart clean */}

// ---------- wiring ----------
initSelectors();
["model","gpu","wq","kvq","ctx","bat","pmt","slaTps","slaTtft"].forEach(id=>el(id).addEventListener("input",render));
[...el("scenario").children].forEach(b=>b.addEventListener("click",()=>applyScenario(b.dataset.v)));
applyScenario("serving");
</script>
</body>
</html>
"""


def main():
    models, gpus, calib = load()
    html = (TEMPLATE
            .replace("/*__MODELS__*/", json.dumps(models))
            .replace("/*__GPUS__*/", json.dumps(gpus))
            .replace("/*__CALIB__*/", json.dumps(calib)))
    out = ROOT / "dashboard.html"
    out.write_text(html)
    tag = " (+calibration)" if calib else ""
    print(f"wrote {out}  ({len(html):,} bytes, {len(models)} models, {len(gpus)} GPUs){tag}")


if __name__ == "__main__":
    main()
