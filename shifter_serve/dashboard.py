"""Built-in stats dashboard: per-request telemetry plus a self-contained HTML page.

Records metadata only (token counts, timings, cache hit kind) - never
prompt or response text. GET / serves the page, GET /stats the JSON snapshot.
"""
import json
import os
import threading
import time
from collections import deque


GPU_BUSY_PATHS = sorted(
    "/sys/class/drm/card%d/device/gpu_busy_percent" % i
    for i in range(16)
    if os.path.exists("/sys/class/drm/card%d/device/gpu_busy_percent" % i))


def gpu_busy_percent():
    """First readable AMD GPU busy %% (0-100), or None."""
    for path in GPU_BUSY_PATHS:
        try:
            with open(path) as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            continue
    return None


class Stats:
    """Per-request telemetry: in-memory ring buffer + optional JSONL history.

    Records metadata only (token counts, timings, cache hit kind) - never
    prompt or response text.
    """

    def __init__(self, name, capacity, log_path="", keep=500):
        self.lock = threading.Lock()
        self.name, self.capacity = name, capacity
        self.log_path = log_path
        self.started = time.time()
        self.requests = deque(maxlen=keep)
        self.n = 0
        self.tot = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
                    "prefilled": 0, "prefill_s": 0.0, "decode_s": 0.0,
                    "spec_rounds": 0, "spec_accepted": 0, "spec_drafted": 0}
        self.cache_hits = {}   # live/active/pinned/disk/miss -> count
        self.finishes = {}     # stop/length/tool_calls -> count

    def record(self, stats, finish, ephemeral=False):
        s = stats
        cached = max(0, s["prompt_tokens"] - s["prefilled"])
        rounds, accepted, drafted = (s.get("spec") or (0, 0, 0))
        rec = {"t": round(time.time(), 3), "n": self.n + 1, "finish": finish,
               "ephemeral": bool(ephemeral),
               "prompt_tokens": s["prompt_tokens"], "completion_tokens": s["completion_tokens"],
               "cached_tokens": cached, "prefilled": s["prefilled"],
               "prefill_s": round(s["prefill_s"], 3), "decode_s": round(s["decode_s"], 3),
               "prefill_tok_s": round(s["prefilled"] / s["prefill_s"], 1) if s["prefill_s"] > 0 else 0.0,
               "tok_s": round(s["tok_s"], 1),
               "spec_rounds": rounds, "spec_accepted": accepted, "spec_drafted": drafted,
               "cache": s.get("cache", "miss")}
        if self.log_path:
            try:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            except OSError:
                pass
        with self.lock:
            self.n += 1
            self.requests.append(rec)
            for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "prefilled",
                      "prefill_s", "decode_s"):
                self.tot[k] += s[k] if k in s else rec[k]
            self.tot["spec_rounds"] += rounds
            self.tot["spec_accepted"] += accepted
            self.tot["spec_drafted"] += drafted
            kind = rec["cache"]
            self.cache_hits[kind] = self.cache_hits.get(kind, 0) + 1
            self.finishes[finish] = self.finishes.get(finish, 0) + 1

    def snapshot(self):
        with self.lock:
            recent = list(self.requests)[-100:]
            tot = dict(self.tot)
            hits = dict(self.cache_hits)
            fin = dict(self.finishes)
        tot["prefill_tok_s"] = round(tot["prefilled"] / tot["prefill_s"], 1) if tot["prefill_s"] > 0 else 0.0
        tot["tok_s"] = round(tot["completion_tokens"] / tot["decode_s"], 1) if tot["decode_s"] > 0 else 0.0
        tot["spec_accept"] = round(tot["spec_accepted"] / tot["spec_drafted"], 3) if tot["spec_drafted"] else 0.0
        return {"model": self.name, "capacity": self.capacity,
                "uptime_s": round(time.time() - self.started, 1),
                "gpu_busy_percent": gpu_busy_percent(),
                "requests": self.n, "totals": tot, "cache_hits": hits, "finishes": fin,
                "recent": recent}


def dashboard_html():
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>shifter-780m \u00b7 dashboard</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--border:#30363d;--fg:#e6edf3;--dim:#8b949e;
      --acc:#f78166;--acc2:#58a6ff;--ok:#3fb950}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
header{display:flex;align-items:baseline;gap:14px;padding:14px 20px;border-bottom:1px solid var(--border)}
header h1{font-size:16px;margin:0;color:var(--acc)}
header .sub{color:var(--dim);font-size:13px}
main{padding:16px 20px;max-width:1200px;margin:0 auto}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:16px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:10px 14px}
.card .v{font-size:22px;font-weight:600}
.card .l{color:var(--dim);font-size:12px;margin-top:2px}
.card .v small{font-size:12px;color:var(--dim);font-weight:400}
section{background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:12px 14px;margin-bottom:16px}
section h2{font-size:13px;margin:0 0 8px;color:var(--dim);text-transform:uppercase;letter-spacing:.05em}
#chart{width:100%;height:160px;display:block}
.legend{display:flex;gap:16px;color:var(--dim);font-size:12px;margin-top:6px}
.legend i{display:inline-block;width:10px;height:3px;margin-right:5px;vertical-align:middle}
table{width:100%;border-collapse:collapse;font-size:13px}
th{color:var(--dim);font-weight:500;text-align:right;padding:4px 8px;border-bottom:1px solid var(--border)}
td{text-align:right;padding:4px 8px;border-bottom:1px solid #21262d;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
.tag{padding:1px 7px;border-radius:10px;font-size:11px;border:1px solid var(--border);color:var(--dim)}
.tag.live{color:var(--ok);border-color:var(--ok)}
.tag.disk,.tag.pinned{color:var(--acc2);border-color:var(--acc2)}
.tag.miss{color:var(--acc);border-color:var(--acc)}
#gpu{font-size:16px;font-weight:600}
footer{color:var(--dim);font-size:12px;text-align:center;padding:8px}
</style>
</head>
<body>
<header><h1>\u26a1 shifter-780m</h1><span class="sub" id="model">\u2026</span>
<span class="sub" style="margin-left:auto">GPU <span id="gpu">\u2013</span></span></header>
<main>
<div class="cards" id="cards"></div>
<section><h2>Decode speed \u2014 last 100 requests</h2>
<canvas id="chart"></canvas>
<div class="legend"><span><i style="background:#f78166"></i>decode tok/s</span>
<span><i style="background:#58a6ff"></i>prefill tok/s</span></div></section>
<section><h2>Recent requests</h2>
<table><thead><tr><th>#</th><th>time</th><th>prompt</th><th>cached</th><th>out</th>
<th>prefill tok/s</th><th>decode tok/s</th><th>cache</th><th>finish</th></tr></thead>
<tbody id="rows"></tbody></table></section>
</main>
<footer>metadata only \u2014 no prompt or response text is recorded</footer>
<script>
const $=id=>document.getElementById(id);
const fmt=n=>n>=1e6?(n/1e6).toFixed(2)+"M":n>=1e3?(n/1e3).toFixed(1)+"k":String(n);
const ago=t=>{const s=Math.max(0,Date.now()/2-t);if(s<60)return Math.round(s)+"s ago";
  if(s<3600)return Math.round(s/60)+"m ago";return Math.round(s/3600)+"h ago";};
function card(v,l){return `<div class="card"><div class="v">${v}</div><div class="l">${l}</div></div>`;}
function render(d){
  $("model").textContent=d.model+" \u00b7 "+fmt(d.capacity)+" ctx";
  $("gpu").textContent=d.gpu_busy_percent==null?"\u2013":d.gpu_busy_percent+"%";
  const t=d.totals,h=d.cache_hits||{};
  const cachedPct=t.prompt_tokens?Math.round(100*t.cached_tokens/t.prompt_tokens):0;
  $("cards").innerHTML=[
    card(fmt(d.requests),"requests"),
    card(fmt(t.prompt_tokens)+" <small>in</small>","prompt tokens"),
    card(fmt(t.completion_tokens)+" <small>out</small>","completion tokens"),
    card(t.tok_s+" <small>avg</small>","decode tok/s (session)"),
    card(t.prefill_tok_s+" <small>avg</small>","prefill tok/s (session)"),
    card(cachedPct+"%","cache hit rate"),
    card(t.spec_drafted?(100*t.spec_accept).toFixed(0)+"%":"\u2013","spec acceptance"),
    card(fmt(Math.round(d.uptime_s))+"s","uptime")
  ].join("");
  const r=d.recent||[];
  $("rows").innerHTML=r.slice().reverse().map(x=>
    `<tr><td>${x.n}</td><td>${ago(x.t*1000)}</td><td>${fmt(x.prompt_tokens)}</td>`+
    `<td>${fmt(x.cached_tokens)}</td><td>${fmt(x.completion_tokens)}</td>`+
    `<td>${x.prefill_tok_s||"\u2013"}</td><td>${x.tok_s||"\u2013"}</td>`+
    `<td><span class="tag ${x.cache}">${x.cache}</span></td><td>${x.finish}</td></tr>`).join("");
  draw(r);}
function draw(r){
  const c=$("chart"),dpr=window.devicePixelRatio||1;
  const w=c.clientWidth,h=c.clientHeight;c.width=w*dpr;c.height=h*dpr;
  const g=c.getContext("2d");g.scale(dpr,dpr);g.clearRect(0,0,w,h);
  if(r.length<2)return;
  const series=[{k:"tok_s",col:"#f78166"},{k:"prefill_tok_s",col:"#58a6ff"}];
  const max=Math.max(1,...r.flatMap(x=>series.map(s=>x[s.k]||0)))*1.1;
  for(const s of series){
    g.beginPath();g.strokeStyle=s.col;g.lineWidth=1.5;
    r.forEach((x,i)=>{const px=i/(r.length-1)*w,py=h-(x[s.k]||0)/max*h;
      i?g.lineTo(px,py):g.moveTo(px,py);});
    g.stroke();}}
async function tick(){
  try{render(await (await fetch("/stats")).json());}catch(e){}
  setTimeout(tick,1500);}
window.addEventListener("resize",()=>tick());
tick();
</script>
</body>
</html>"""

