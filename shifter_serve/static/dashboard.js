const green = '#5de7ac', blue = '#6dcaff';
const fmt = n => n.toLocaleString('en-US');
const clock = t => new Date(t*1000).toTimeString().slice(0,8);
const rate = n => n > 0 ? n : '—';
let snapshot, historyKey, gpu = [];

// The horizontal axis is elapsed wall time, not the request index.
function plot(id, points, color, axes = false, ceiling = 0) {
  const canvas = $(id), w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const scale = Math.min(2, devicePixelRatio || 1);
  if (canvas.width !== Math.round(w*scale) || canvas.height !== Math.round(h*scale)) {
    canvas.width = Math.round(w*scale);
    canvas.height = Math.round(h*scale);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(scale,0,0,scale,0,0);
  ctx.clearRect(0,0,w,h);
  const top = ceiling || Math.max(1,...points.map(p => p.y))*1.08;
  const start = points[0]?.t, end = points.at(-1)?.t;
  const left = axes ? 48 : 2, base = h - (axes ? 24 : 3);
  ctx.font = '11px system-ui';
  ctx.fillStyle = '#a1afc0';
  if (axes) {
    if (!points.length) {ctx.fillText('Waiting for samples',12,h/2); return;}
    for (let i=0; i<=3; i++) {
      const y = base-(base-12)*i/3;
      ctx.fillText(String(Math.round(top*i/3*10)/10),0,y+3);
      ctx.fillStyle = '#28323e'; ctx.fillRect(left,y,w-left,1); ctx.fillStyle = '#a1afc0';
    }
    ctx.fillText(clock(start),left,h-4);
    if (start !== end) {ctx.textAlign = 'right'; ctx.fillText(clock(end),w,h-4); ctx.textAlign = 'left';}
  }
  ctx.strokeStyle = ctx.fillStyle = color;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (const {t,y} of points) {
    const x = left + (w-left-3)*(end === start ? .5 : (t-start)/(end-start));
    const py = base - y/top*(base-(axes ? 12 : 3));
    ctx.lineTo(x,py);
    if (axes || points.length === 1) ctx.fillRect(x-1.5,py-1.5,3,3);
  }
  ctx.stroke();
}
function distribution(samples, unit) {
  if (!samples.length) return '—';
  const sorted = samples.slice().sort((a,b) => a-b);
  const quantile = p => sorted[Math.ceil(sorted.length*p)-1];
  return `P50 ${quantile(.5)} · P95 ${quantile(.95)} ${unit}`;
}
function recent() {return snapshot.recent.slice(-Number($('window').value));}
function charts() {
  if (!snapshot) return;
  const r = recent();
  for (const [name,key,color] of [['decode','tok_s',green],['prefill','prefill_tok_s',blue]]) {
    const points = r.filter(x => x[key]>0).map(x => ({t:x.t,y:x[key]}));
    plot(name+'Spark', points, color);
    plot(name+'Chart', points, color, true);
    set(name+'Stats', distribution(points.map(p => p.y),'tok/s'));
  }
  plot('cacheSpark',r.filter(x => x.prompt_tokens).map(x => ({t:x.t,y:100*x.cached_tokens/x.prompt_tokens})),green,false,100);
  const ttft = r.filter(x => x.ttft_s != null).map(x => Math.round(x.ttft_s*1000));
  set('latency', `Engine TTFT · ${distribution(ttft,'ms')} · ${ttft.length} samples`);
}
function table() {
  const rows = $('rows'), filter = $('filter').value;
  // Reuse unchanged rows, including their focus and expansion state.
  const existing = new Map([...rows.querySelectorAll('button')].map(b => [b.dataset.id,b.closest('tr')]));
  const records = recent().reverse().filter(x => !filter || x.finish === filter);
  $('empty').hidden = !!records.length;
  set('empty', filter ? 'No matching requests' : 'No requests yet');
  let before = rows.firstChild;
  for (const x of records) {
    const id = `${x.t}:${x.n}`;
    if (existing.has(id)) {
      before = existing.get(id).nextSibling.nextSibling;
      existing.delete(id);
      continue;
    }
    const row = el('tr'), detail = el('tr');
    rows.insertBefore(row,before); rows.insertBefore(detail,before);
    const button = el('button');
    button.dataset.id = id;
    row.insertCell().append(button);
    for (const v of [x.finish,fmt(x.prefilled),fmt(x.cached_tokens),fmt(x.completion_tokens),seconds(x.ttft_s),rate(x.prefill_tok_s),rate(x.tok_s),x.cache]) row.insertCell().textContent = v;
    detail.className = 'detail';
    const td = detail.insertCell(); td.colSpan = 9;
    td.textContent = `#${x.n} · ${x.ephemeral?'Ephemeral':'Session'} · ${fmt(x.prompt_tokens)} prompt tokens · ${fmt(x.cached_tokens)} cached (${x.cache}) · TTFT ${seconds(x.ttft_s)} · Prefill ${seconds(x.prefill_s)} (${rate(x.prefill_tok_s)} tok/s) · Decode ${seconds(x.decode_s)} (${rate(x.tok_s)} tok/s) · Speculative: ${x.spec_accepted}/${x.spec_drafted} accepted in ${x.spec_rounds} rounds`;
    function open(value) {
      detail.hidden = !value;
      button.setAttribute('aria-expanded',String(value));
      button.textContent = `${value?'▾':'▸'} ${clock(x.t)}`;
    }
    open(false);
    button.onclick = () => open(detail.hidden);
  }
  for (const row of existing.values()) {
    row.nextSibling.remove(); row.remove();
  }
}
function render(d) {
  if (snapshot && d.uptime_s < snapshot.uptime_s) {gpu = []; historyKey = null;}
  snapshot = d;
  const t = d.totals, live = d.busy && d.live.active ? d.live : {};
  const last = d.recent.at(-1) || {};
  const phase = !d.busy ? 'Idle' : live.decode_start ? 'Generating' : live.active ? 'Prefilling' : 'Waiting';
  state(phase);
  set('model',d.model);
  set('uptime',`Up ${Math.floor(d.uptime_s/3600)}h ${Math.floor(d.uptime_s/60)%60}m`);
  set('activity', live.decode_start ? `${live.out_tokens} generated · ${seconds(live.elapsed_s)}` :
    live.prefill_total ? `Prefill ${fmt(live.prefill_done)} / ${fmt(live.prefill_total)}` : d.busy ? phase : 'Ready for requests');
  const ratio = d.context_len / d.capacity || 0;
  set('context',d.context_len == null ? 'Context unavailable' : `Context ${fmt(d.context_len)} / ${fmt(d.capacity)} · ${percent(d.context_len,d.capacity)}`);
  $('fill').style.width = Math.min(100,ratio*100)+'%';
  $('fill').style.background = category(ratio);
  for (const [name,key] of [['decode','tok_s'],['prefill','prefill_tok_s']]) {
    set(name,rate(live[key] ?? last[key]));
    set(name+'Note',`${live[key] != null?'Current':'Last'} · session avg ${rate(t[key])}`);
  }
  set('gpu', d.gpu_busy_percent == null ? '—' : d.gpu_busy_percent+'%');
  const hw = [];
  if (d.temperature_c != null) hw.push(d.temperature_c+' °C');
  if (d.power_w > 0) {
    hw.push(d.power_w+' W');
    if (live.tok_s) hw.push((live.tok_s/d.power_w).toFixed(2)+' tok/J');
  }
  set('hardware',hw.join(' · ') || 'GPU busy');
  $('hardware').title = 'hwmon sensor; power may cover the whole APU. Efficiency is an estimate.';
  if (d.gpu_busy_percent != null) {
    gpu.push({t:d.uptime_s,y:d.gpu_busy_percent});
    if (gpu.length > 80) gpu.shift();
    plot('gpuSpark',gpu,blue,false,100);
  }
  set('cache',percent(t.cached_tokens,t.prompt_tokens));
  set('cached',`${fmt(t.cached_tokens)} cached tokens`);
  set('requests',`${fmt(d.requests)} requests`);
  set('input',`${fmt(t.prompt_tokens)} input`);
  set('output',`${fmt(t.completion_tokens+(live.out_tokens || 0))} output`);
  set('spec',`Speculative ${percent(t.spec_accepted,t.spec_drafted)} · ${fmt(t.spec_accepted)}/${fmt(t.spec_drafted)}`);
  const key = `${d.requests}:${last.t}`;
  if (historyKey !== key) {
    historyKey = key;
    for (const name of Object.keys(d.finishes)) {
      if (![...$('filter').options].some(o => o.value === name)) $('filter').add(new Option(name,name));
    }
    charts(); table();
  }
}
$('window').onchange = () => {if (snapshot) {charts(); table();}};
$('filter').onchange = () => {if (snapshot) table();};
new ResizeObserver(() => {charts(); plot('gpuSpark',gpu,blue,false,100);}).observe($('decodeChart'));

// A resize never starts a fetch. Keep at most one outstanding request and timer.
let timer, pending = false;
async function tick() {
  if (pending || document.hidden) return;
  pending = true;
  let delay = 5000;
  try {
    const res = await fetch('/stats',{cache:'no-store',signal:AbortSignal.timeout(6000)});
    if (!res.ok) throw Error(res.status);
    const data = await res.json();
    render(data);
    delay = data.busy ? 1500 : 3000;
  } catch (e) {
    state('Offline',true);
    set('activity','Telemetry unavailable · showing last snapshot');
  } finally {
    pending = false;
    if (!document.hidden) timer = setTimeout(tick,delay);
  }
}
document.addEventListener('visibilitychange',() => {clearTimeout(timer); tick();});
tick();
