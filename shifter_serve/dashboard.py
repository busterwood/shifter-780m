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
        self.busy = 0          # in-flight requests (dashboard "generating" state)
        self.live = {"active": False, "out_tokens": 0, "decode_start": 0.0,
                     "prefill_s": 0.0, "prefill_tokens": 0, "t0": 0.0,
                     "prefill_done": 0, "prefill_total": 0, "prefill_elapsed": 0.0}

    def begin(self):
        with self.lock:
            self.busy += 1

    def end(self):
        with self.lock:
            self.busy = max(0, self.busy - 1)

    def live_start(self):
        with self.lock:
            self.live.update(active=True, out_tokens=0, decode_start=0.0,
                             prefill_s=0.0, prefill_tokens=0, t0=time.time(),
                             prefill_done=0, prefill_total=0, prefill_elapsed=0.0)

    def live_prefill_progress(self, done, total, elapsed_s):
        """Mid-prefill progress (same ticks the terminal progress lines use), so the
        dashboard can show prefill speed and percent while the prompt is still feeding."""
        with self.lock:
            self.live["prefill_done"] = done
            self.live["prefill_total"] = total
            self.live["prefill_elapsed"] = elapsed_s

    def live_prefill_done(self, prefill_s, tokens=0):
        with self.lock:
            self.live["prefill_s"] = prefill_s
            self.live["prefill_tokens"] = tokens

    def live_decode_start(self, when):
        with self.lock:
            self.live["decode_start"] = when

    def live_token(self):
        with self.lock:
            self.live["out_tokens"] += 1

    def live_end(self):
        with self.lock:
            self.live["active"] = False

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
            busy = bool(self.busy)
        tot["prefill_tok_s"] = round(tot["prefilled"] / tot["prefill_s"], 1) if tot["prefill_s"] > 0 else 0.0
        tot["tok_s"] = round(tot["completion_tokens"] / tot["decode_s"], 1) if tot["decode_s"] > 0 else 0.0
        tot["spec_accept"] = round(tot["spec_accepted"] / tot["spec_drafted"], 3) if tot["spec_drafted"] else 0.0
        live = dict(self.live)
        if live["active"]:
            now = time.time()
            if live["decode_start"]:
                live["tok_s"] = round(live["out_tokens"] / max(1e-6, now - live["decode_start"]), 1)
            if live["prefill_s"] > 0 and live["prefill_tokens"]:
                live["prefill_tok_s"] = round(live["prefill_tokens"] / live["prefill_s"], 1)
            elif not live["decode_start"] and live["prefill_elapsed"] > 0 and live["prefill_done"] > 0:
                # still feeding: report the running prefill rate from progress ticks
                live["prefill_tok_s"] = round(live["prefill_done"] / live["prefill_elapsed"], 1)
            live["elapsed_s"] = round(now - live["t0"], 1)
        return {"model": self.name, "capacity": self.capacity,
                "uptime_s": round(time.time() - self.started, 1),
                "busy": busy, "live": live,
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
:root{--bg:#0a0c0f;--panel:#12151b;--panel2:#181d25;--border:#222937;--border2:#2d3646;
--fg:#e8ecf2;--dim:#8b95a5;--dim2:#5b6575;--green:#4ade80;--blue:#60a5fa;--amber:#fbbf24;
--red:#f87171;--violet:#a78bfa;--cyan:#22d3ee}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.5 Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-font-smoothing:antialiased}
header{border-bottom:1px solid var(--border);position:sticky;top:0;z-index:5;
background:linear-gradient(180deg,rgba(20,24,32,.92),rgba(10,12,15,.88));backdrop-filter:blur(10px)}
header .bar{display:flex;align-items:center;gap:10px;padding:11px 24px;max-width:1280px;margin:0 auto}
header .accent{height:2px;background:linear-gradient(90deg,transparent 5%,rgba(74,222,128,.55) 35%,
rgba(34,211,238,.55) 65%,transparent 95%)}
.brand{display:flex;align-items:center;gap:8px;font-size:15px;font-weight:700;letter-spacing:.02em;
white-space:nowrap;margin-right:6px}
.brand .bolt{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;
border-radius:8px;background:linear-gradient(135deg,rgba(74,222,128,.18),rgba(34,211,238,.14));
border:1px solid rgba(74,222,128,.3);font-size:13px}
.brand b{color:var(--green)}
.grow{flex:1}
.pill{display:inline-flex;align-items:center;gap:7px;padding:5px 13px;border-radius:999px;
border:1px solid var(--border2);background:var(--panel);font-size:12.5px;color:var(--dim);white-space:nowrap}
.pill b{color:var(--fg);font-weight:600;font-variant-numeric:tabular-nums}
.pill svg{width:13px;height:13px;stroke:currentColor;fill:none;stroke-width:1.8;
stroke-linecap:round;stroke-linejoin:round;flex:none}
.pill .dot{width:7px;height:7px;border-radius:50%;background:var(--dim2)}
.pill.on{color:var(--green);border-color:rgba(74,222,128,.35);background:rgba(74,222,128,.08)}
.pill.on .dot{background:var(--green);box-shadow:0 0 8px rgba(74,222,128,.8);animation:pulse 1.6s infinite}
.pill .meter{width:46px;height:4px;border-radius:2px;background:var(--panel2);overflow:hidden}
.pill .meter i{display:block;height:100%;width:0;border-radius:2px;
background:linear-gradient(90deg,var(--blue),var(--cyan));transition:width .5s}
a.pill:hover{border-color:var(--dim2);color:var(--fg)}
@keyframes pulse{50%{opacity:.45}}
main{padding:20px 24px 8px;max-width:1280px;margin:0 auto}
section.panel{background:var(--panel);border:1px solid var(--border);border-radius:14px;
padding:16px 18px;margin-bottom:16px}
.state-top{display:flex;align-items:flex-start;justify-content:space-between;gap:12px}
.state-label{font-size:11.5px;color:var(--dim);text-transform:uppercase;letter-spacing:.08em}
.state-activity{font-size:15px;font-weight:600;margin-top:4px}
.state-right{color:var(--dim);font-size:13px;font-variant-numeric:tabular-nums;text-align:right}
.state-meta{color:var(--dim);font-size:13px;margin-top:6px;font-variant-numeric:tabular-nums;
overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.state-meta b{color:var(--fg);font-weight:600}
.ctxbar{height:6px;border-radius:3px;background:var(--panel2);margin-top:14px;overflow:hidden}
.ctxfill{height:100%;width:0;border-radius:3px;background:linear-gradient(90deg,var(--green),var(--cyan));
transition:width .6s}
.ctxmeta{display:flex;justify-content:space-between;color:var(--dim2);font-size:11.5px;margin-top:6px;
font-variant-numeric:tabular-nums}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(235px,1fr));gap:14px;margin-bottom:16px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:14px 16px;
display:flex;flex-direction:column;gap:6px;min-height:120px}
.card .head{display:flex;align-items:center;gap:8px;color:var(--dim);font-size:11.5px;
text-transform:uppercase;letter-spacing:.07em}
.card .head svg{width:14px;height:14px;stroke:currentColor;fill:none;stroke-width:1.8;
stroke-linecap:round;stroke-linejoin:round;flex:none}
.card .v{font-size:26px;font-weight:700;letter-spacing:-.01em;font-variant-numeric:tabular-nums;line-height:1.15}
.card .v small{font-size:13px;color:var(--dim);font-weight:500;margin-left:4px}
.card .s{color:var(--dim);font-size:12px;font-variant-numeric:tabular-nums}
.card .s b{color:var(--fg);font-weight:600}
.card canvas{width:100%;height:34px;margin-top:auto;display:block}
h2.sec{font-size:11.5px;color:var(--dim);text-transform:uppercase;letter-spacing:.08em;margin:0 0 10px}
#chart{width:100%;height:170px;display:block}
.legend{display:flex;gap:18px;color:var(--dim);font-size:12px;margin-top:8px}
.legend i{display:inline-block;width:10px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
table{width:100%;border-collapse:collapse;font-size:13px}
th{color:var(--dim2);font-weight:600;text-align:right;padding:6px 10px;border-bottom:1px solid var(--border);
text-transform:uppercase;font-size:10.5px;letter-spacing:.06em}
td{text-align:right;padding:7px 10px;border-bottom:1px solid #1a1f29;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
tr:last-child td{border-bottom:none}
.tag{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11px;
border:1px solid var(--border2);color:var(--dim)}
.tag.live{color:var(--green);border-color:rgba(74,222,128,.4)}
.tag.disk,.tag.pinned{color:var(--blue);border-color:rgba(96,165,250,.4)}
.tag.miss{color:var(--amber);border-color:rgba(251,191,36,.4)}
.st{display:inline-flex;align-items:center;gap:6px}
.st .dot{width:6px;height:6px;border-radius:50%;background:var(--dim2)}
.st.done,.st.stop{color:var(--green)} .st.done .dot,.st.stop .dot{background:var(--green)}
.st.length{color:var(--amber)} .st.length .dot{background:var(--amber)}
.st.tool_calls{color:var(--violet)} .st.tool_calls .dot{background:var(--violet)}
.st.abort,.st.error{color:var(--red)} .st.abort .dot,.st.error .dot{background:var(--red)}
footer{color:var(--dim2);font-size:12px;text-align:center;padding:10px 0 18px}
</style>
</head>
<body>
<header>
  <div class="bar">
    <div class="brand"><span class="bolt">\u26a1</span>shifter<b>-780m</b></div>
    <span class="pill" id="status"><span class="dot"></span><span id="status-text">idle</span></span>
    <span class="grow"></span>
    <span class="pill" title="GPU busy"><svg viewBox="0 0 24 24"><rect x="3" y="7" width="18" height="10" rx="2"/><circle cx="9" cy="12" r="2.2"/><path d="M15 10v4M18 10v4"/></svg>GPU&nbsp;<b id="gpu">\u2013</b><span class="meter"><i id="gpu-meter"></i></span></span>
    <span class="pill" title="uptime"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 3"/></svg><b id="uptime">\u2013</b></span>
    <a class="pill" href="/chat">chat \u2192</a>
  </div>
  <div class="accent"></div>
</header>
<main>
<section class="panel">
  <div class="state-top">
    <div style="min-width:0"><div class="state-label">Model state</div>
    <div class="state-activity" id="activity">Idle</div>
    <div class="state-meta" id="state-meta"></div></div>
    <div class="state-right" id="state-right"></div>
  </div>
  <div class="ctxbar"><div class="ctxfill" id="ctxfill"></div></div>
  <div class="ctxmeta"><span id="ctx-text">context \u2013</span><span id="ctx-cap"></span></div>
</section>
<div class="cards" id="cards"></div>
<section class="panel"><h2 class="sec">Throughput \u2014 last 100 requests</h2>
<canvas id="chart"></canvas>
<div class="legend"><span><i style="background:#4ade80"></i>decode tok/s</span>
<span><i style="background:#60a5fa"></i>prefill tok/s</span></div></section>
<section class="panel"><h2 class="sec">Recent requests</h2>
<table><thead><tr><th>time</th><th>status</th><th>in</th><th>cached</th><th>out</th>
<th>prefill t/s</th><th>decode t/s</th><th>cache</th></tr></thead>
<tbody id="rows"></tbody></table></section>
</main>
<footer>metadata only \u2014 no prompt or response text is recorded</footer>
<script>
const $=id=>document.getElementById(id);
const fmt=n=>n>=1e6?(n/1e6).toFixed(2)+"M":n>=1e3?(n/1e3).toFixed(1)+"k":String(n);
const hhmmss=t=>new Date(t).toTimeString().slice(0,8);
const upfmt=s=>{s=Math.round(s||0);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);
return h?`${h}h ${m}m`:m?`${m}m ${s%60}s`:`${s}s`};
const ICONS={
 chip:'<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
 gauge:'<path d="M12 15l4-6"/><path d="M4 18a9 9 0 1 1 16 0"/>',
 gpu:'<rect x="3" y="7" width="18" height="10" rx="2"/><circle cx="9" cy="12" r="2.2"/><path d="M15 10v4M18 10v4"/>',
 inbox:'<path d="M12 3v10m0 0l-4-4m4 4l4-4"/><path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"/>',
 outbox:'<path d="M12 21V11m0 0l-4 4m4-4l4 4"/><path d="M4 7V5a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v2"/>',
 db:'<ellipse cx="12" cy="6" rx="8" ry="3"/><path d="M4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
 bolt:'<path d="M13 2L4 14h6l-1 8 9-12h-6l1-8z"/>',
 clock:'<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 3"/>'};
const icon=n=>`<svg viewBox="0 0 24 24">${ICONS[n]||""}</svg>`;
let gpuHist=[];
function spark(cv,data,col){
  const dpr=window.devicePixelRatio||1,w=cv.clientWidth||200,h=cv.clientHeight||34;
  cv.width=w*dpr;cv.height=h*dpr;const g=cv.getContext("2d");g.scale(dpr,dpr);g.clearRect(0,0,w,h);
  if(data.length<2)return;
  const max=Math.max(1e-9,...data)*1.15;
  g.beginPath();
  data.forEach((v,i)=>{const x=i/(data.length-1)*w,y=h-3-v/max*(h-6);i?g.lineTo(x,y):g.moveTo(x,y);});
  g.strokeStyle=col;g.lineWidth=1.6;g.stroke();
  g.lineTo(w,h);g.lineTo(0,h);g.closePath();
  const grad=g.createLinearGradient(0,0,0,h);grad.addColorStop(0,col+"33");grad.addColorStop(1,col+"00");
  g.fillStyle=grad;g.fill();}
function card(ic,label,v,unit,s,sparkData,sparkCol){
  return `<div class="card"><div class="head">${icon(ic)}${label}</div>
  <div class="v">${v}${unit?`<small>${unit}</small>`:""}</div>
  ${s?`<div class="s">${s}</div>`:""}
  ${sparkData&&sparkData.length>1?`<canvas data-spark='${JSON.stringify(sparkData)}' data-col="${sparkCol||"#4ade80"}"></canvas>`:""}</div>`;}
function render(d){
  $("gpu").textContent=d.gpu_busy_percent==null?"\u2013":d.gpu_busy_percent+"%";
  const busy=!!d.busy,live=d.live||{},liveActive=!!live.active;
  const liveTokS=liveActive&&live.tok_s!=null?live.tok_s:null;
  const livePreTokS=liveActive&&live.prefill_tok_s!=null?live.prefill_tok_s:null;
  const liveOut=liveActive?(live.out_tokens||0):0;
  const preTotal=liveActive?(live.prefill_total||0):0,preDone=liveActive?(live.prefill_done||0):0;
  const prefilling=busy&&preTotal>0&&!live.decode_start;
  $("status").className="pill"+(busy?" on":"");
  $("status-text").textContent=busy?(prefilling?"prefilling":"generating"):"idle";
  const gp=d.gpu_busy_percent;
  $("gpu-meter").style.width=(gp==null?0:Math.min(100,gp))+"%";
  $("uptime").textContent=upfmt(d.uptime_s);
  const t=d.totals;
  const fresh=Math.max(0,t.prompt_tokens-t.cached_tokens);
  const cachedPct=t.prompt_tokens?Math.round(100*t.cached_tokens/t.prompt_tokens):0;
  const last=(d.recent||[]).slice(-1)[0]||{};
  $("activity").textContent=busy?(prefilling?"Prefilling":"Generating"):"Idle";
  $("state-meta").innerHTML=`${d.model} \u00b7 capacity <b>${fmt(d.capacity)}</b> \u00b7 requests <b>${fmt(d.requests)}</b>`+
    (prefilling?` \u00b7 prefill <b>${fmt(preDone)}/${fmt(preTotal)}</b> (${Math.round(100*preDone/preTotal)}%)`:"");
  $("state-right").textContent=busy?(liveTokS!=null?liveTokS+" tok/s":(last.tok_s||0)+" tok/s"):"";
  const cl=d.context_len||0,pct=d.capacity?Math.min(100,100*cl/d.capacity):0;
  $("ctxfill").style.width=pct+"%";
  $("ctx-text").textContent="context "+fmt(cl)+" tokens ("+pct.toFixed(1)+"%)";
  $("ctx-cap").textContent="capacity "+fmt(d.capacity);
  if(d.gpu_busy_percent!=null){gpuHist.push(d.gpu_busy_percent);if(gpuHist.length>80)gpuHist.shift();}
  $("cards").innerHTML=[
    card("chip","Prefill speed",livePreTokS!=null?livePreTokS:(last.prefill_tok_s||"\u2013"),"tok/s",
      (prefilling?`now <b>${Math.round(100*preDone/preTotal)}%</b> \u00b7 `:"")+`session avg <b>${t.prefill_tok_s}</b> tok/s`),
    card("gauge","Decode speed",liveTokS!=null?liveTokS:(last.tok_s||"\u2013"),"tok/s",
      `session avg <b>${t.tok_s}</b> tok/s`),
    card("gpu","GPU load",d.gpu_busy_percent==null?"\u2013":d.gpu_busy_percent,"%",
      "GPU busy",gpuHist,"#60a5fa"),
    card("inbox","Input tokens",fmt(fresh),"",
      `cache reads <b>${fmt(t.cached_tokens)}</b> (${cachedPct}% hit)`),
    card("outbox","Output tokens",fmt(t.completion_tokens+liveOut),"",
      `per request <b>${d.requests?fmt(Math.round(t.completion_tokens/d.requests)):"\u2013"}</b>`),
    card("bolt","Speculative",t.spec_drafted?(100*t.spec_accept).toFixed(0)+"%":"\u2013","",
      t.spec_drafted?`accepted <b>${fmt(t.spec_accepted)}</b> / drafted ${fmt(t.spec_drafted)}`:"drafting disabled"),
    card("clock","Session",fmt(d.requests),"req",
      `uptime <b>${fmt(Math.round(d.uptime_s))}s</b> \u00b7 decoding ${fmt(Math.round(t.decode_s))}s`)
  ].join("");
  document.querySelectorAll("canvas[data-spark]").forEach(cv=>
    spark(cv,JSON.parse(cv.dataset.spark),cv.dataset.col));
  const r=(d.recent||[]).slice(-10).reverse();
  $("rows").innerHTML=r.map(x=>{
    const xf=Math.max(0,x.prompt_tokens-x.cached_tokens);
    return `<tr><td>${hhmmss(x.t*1000)}</td>`+
    `<td><span class="st ${x.finish}"><span class="dot"></span>${x.finish}</span></td>`+
    `<td>${fmt(xf)}</td><td>${fmt(x.cached_tokens)}</td><td>${fmt(x.completion_tokens)}</td>`+
    `<td>${x.prefill_tok_s||"\u2013"}</td><td>${x.tok_s||"\u2013"}</td>`+
    `<td><span class="tag ${x.cache}">${x.cache}</span></td></tr>`;}).join("");
  draw(d.recent||[]);}
function draw(r){
  const c=$("chart"),dpr=window.devicePixelRatio||1;
  const w=c.clientWidth,h=c.clientHeight;c.width=w*dpr;c.height=h*dpr;
  const g=c.getContext("2d");g.scale(dpr,dpr);g.clearRect(0,0,w,h);
  const padL=44,padR=8,padT=8,padB=20;
  const iw=w-padL-padR,ih=h-padT-padB;
  const series=[{k:"tok_s",col:"#4ade80"},{k:"prefill_tok_s",col:"#60a5fa"}];
  const rawMax=r.length?Math.max(1,...r.flatMap(x=>series.map(s=>x[s.k]||0))):1;
  const p=Math.pow(10,Math.floor(Math.log10(rawMax*1.05)));
  const n=rawMax*1.05/p;
  const max=(n<=1?1:n<=2?2:n<=2.5?2.5:n<=5?5:10)*p;
  const steps=4;
  g.font="10.5px Inter,system-ui,sans-serif";
  for(let i=0;i<=steps;i++){
    const val=max*i/steps,y=Math.round(padT+ih-val/max*ih)+.5;
    g.strokeStyle=i?"#1a1f29":"#2d3646";g.lineWidth=1;
    g.beginPath();g.moveTo(padL,y);g.lineTo(w-padR,y);g.stroke();
    g.fillStyle="#5b6575";g.textAlign="right";g.textBaseline="middle";
    g.fillText(String(Math.round(val*10)/10),padL-7,y);
  }
  if(r.length<2)return;
  g.fillStyle="#5b6575";g.textBaseline="top";
  g.textAlign="left";g.fillText(hhmmss(r[0].t*1000),padL,h-padB+6);
  g.textAlign="center";g.fillText(hhmmss(r[Math.floor((r.length-1)/2)].t*1000),padL+iw/2,h-padB+6);
  g.textAlign="right";g.fillText(hhmmss(r[r.length-1].t*1000),w-padR,h-padB+6);
  for(const s of series){
    g.beginPath();g.strokeStyle=s.col;g.lineWidth=1.6;
    r.forEach((x,i)=>{const px=padL+i/(r.length-1)*iw,py=padT+ih-(x[s.k]||0)/max*ih;
      i?g.lineTo(px,py):g.moveTo(px,py);});
    g.stroke();
    g.lineTo(padL+iw,padT+ih);g.lineTo(padL,padT+ih);g.closePath();
    const grad=g.createLinearGradient(0,padT,0,padT+ih);
    grad.addColorStop(0,s.col+"26");grad.addColorStop(1,s.col+"00");
    g.fillStyle=grad;g.fill();}}
async function tick(){
  try{render(await (await fetch("/stats")).json());}catch(e){}
  setTimeout(tick,1500);}
window.addEventListener("resize",()=>tick());
tick();
</script>
</body>
</html>"""


