// Mirror of the dashboard's inline JS engine, run headless to compare vs Python.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const MODELS = JSON.parse(readFileSync(join(ROOT,"data/models.json"))).models.filter(m=>!Object.keys(m).some(k=>k.startsWith("_")));
const GPUS = JSON.parse(readFileSync(join(ROOT,"data/gpus.json"))).gpus.filter(g=>!Object.keys(g).some(k=>k.startsWith("_")));

const QUANT_BYTES = {fp32:4, fp16:2, bf16:2, fp8:1, int8:1, int4:0.5};
const QUANT_TFLOPS = {fp32:"fp16", fp16:"fp16", bf16:"bf16", fp8:"fp8", int8:"int8", int4:"int4"};
const GB=1e9, TFLOP=1e12, USABLE=0.92, MAX_GPUS=64;
const PRESETS = {
  serving:{wq:"fp16",kvq:"fp16",ctx:4096,prompt:1024,batch:32,mfu:0.45,mbu:0.75,tp:0.92,ohf:0.12,ohfix:2.0},
  local:  {wq:"int4",kvq:"fp16",ctx:4096,prompt:512, batch:1, mfu:0.30,mbu:0.65,tp:0.85,ohf:0.08,ohfix:1.0},
};
const byId=a=>Object.fromEntries(a.map(x=>[x.id,x])); const M=byId(MODELS),G=byId(GPUS);
const headDim=m=>m.head_dim||Math.floor(m.hidden/m.n_heads);
const kvBytesPerToken=(m,kvB)=> m.kv_bytes_per_token_override!=null ? m.kv_bytes_per_token_override*(kvB/2) : 2*m.n_layers*m.n_kv_heads*headDim(m)*kvB;
const weightsGb=(m,wq)=>m.params_total_b*QUANT_BYTES[wq];
const kvCacheGb=(m,c)=>kvBytesPerToken(m,QUANT_BYTES[c.kvq])*c.ctx*c.batch/GB;
function memory(m,c){const w=weightsGb(m,c.wq),kv=kvCacheGb(m,c);const oh=c.ohf*(w+kv)+c.ohfix;return {w,kv,oh,total:w+kv+oh};}
function minGpus(m,g,c){const need=memory(m,c).total,per=g.vram_gb*USABLE;for(let n=1;n<=MAX_GPUS;n++)if(per*n>=need)return n;return null;}
const scaled=(x,n,tp)=>n<=1?x:x*(1+(n-1)*tp);
function performance(m,g,c,n){
  const tkey=QUANT_TFLOPS[c.wq]||"fp16";
  const aggTf=scaled(g.tflops[tkey]||g.tflops.fp16,n,c.tp), aggBw=scaled(g.mem_bandwidth_gb_s,n,c.tp);
  const ttft=(2*m.params_active_b*1e9*c.prompt)/(aggTf*TFLOP*c.mfu);
  const activeW=m.params_active_b*1e9*QUANT_BYTES[c.wq], kvPerSeq=kvBytesPerToken(m,QUANT_BYTES[c.kvq])*c.ctx;
  const step=(activeW+c.batch*kvPerSeq)/(aggBw*GB*c.mbu), agg=c.batch/step;
  return {ttft, agg, perUser:agg/c.batch, bottleneck:(c.batch*kvPerSeq>activeW)?"kv":"weights"};
}
function plan(m,g,c){const mem=memory(m,c),n=minGpus(m,g,c)||0;const perf=performance(m,g,c,Math.max(n,1));return {mem,n,perf};}
function recommend(m,c,target,maxTtftMs){
  const rows=GPUS.map(g=>{
    const floor=minGpus(m,g,c); let chosen=null;
    if(floor!=null){for(let n=floor;n<=MAX_GPUS;n++){const perf=performance(m,g,c,n);
      let ok=perf.perUser>=target; if(maxTtftMs!=null&&perf.ttft*1000>maxTtftMs)ok=false; if(ok){chosen=n;break;}}}
    const n=chosen||floor||MAX_GPUS; const perf=performance(m,g,c,n);
    return {gpu_id:g.id, n, meets:chosen!=null, per_user:+perf.perUser.toFixed(1), cost:Math.round(g.price_usd*n)};
  });
  rows.sort((a,b)=>(a.meets===b.meets)?(a.cost-b.cost):(a.meets?-1:1));
  return rows;
}

const CASES=[
  ["llama31-70b","h100_80g_sxm","serving",{}],
  ["llama31-8b","rtx4090_24g","local",{}],
  ["deepseek-v3","b200_192g_sxm","serving",{ctx:8192}],
  ["command-r-35b","h200_141g_sxm","serving",{ctx:16384,batch:8}],
  ["gemma2-9b","l40s_48g","serving",{}],
];
const out=CASES.map(([mid,gid,sc,ov])=>{
  const c={...PRESETS[sc],...ov}; const p=plan(M[mid],G[gid],c);
  return {case:`${mid}/${gid}/${sc}`, total_gb:+p.mem.total.toFixed(3), kv_gb:+p.mem.kv.toFixed(3),
    n_gpus:p.n, per_user:+p.perf.perUser.toFixed(3), agg:+p.perf.agg.toFixed(2),
    ttft_ms:+(p.perf.ttft*1000).toFixed(3), bottleneck:p.perf.bottleneck};
});
const recOut = recommend(M["llama31-70b"], PRESETS.serving, 30, null);
console.log(JSON.stringify({plan:out, recommend:recOut}, null, 2));
