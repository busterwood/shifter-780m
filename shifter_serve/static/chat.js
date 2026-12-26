// Opening telemetry must not destroy an unsaved conversation or stop its stream.
const dashboard = document.querySelector('nav a[href="/dashboard"]');
dashboard.target = '_blank'; dashboard.rel = 'noopener';
const main = $('main'), input = $('input'), thread = $('thread');
let model = '', capacity = 0, controller, loading = 0, follow = true;
let messages = [], pending = [], options = {}, savedId = null;
const notice = text => set('notice',text);
async function connect() {
  try {
    const response = await fetch('/v1/models',{signal:AbortSignal.timeout(6000)});
    if (!response.ok) throw Error(response.status);
    const info = (await response.json()).data[0];
    model = info.id; capacity = info.max_model_len;
    set('model',model); $('model').title = model;
    if (!controller) state('Ready');
  } catch {set('model','Retry on send'); state('Offline',true);}
}
connect();
function bottom() {if (follow) main.scrollTop = main.scrollHeight;}
main.onscroll = () => {
  follow = main.scrollHeight - main.clientHeight - main.scrollTop < 48;
  $('jump').hidden = follow;
};
$('jump').onclick = () => {follow = true; bottom();};
function fit() {
  document.documentElement.style.setProperty('--height',`${window.visualViewport?.height || innerHeight}px`);
  bottom();
}
window.visualViewport?.addEventListener('resize',fit);
window.addEventListener('resize',fit); fit();
function autosize() {input.style.height = 'auto'; input.style.height = input.scrollHeight+'px';}
input.oninput = autosize;
input.onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {e.preventDefault(); send();}
};
function focusInput() {if (!matchMedia('(pointer:coarse)').matches) input.focus();}
focusInput();
$('settings').onclick = () => {
  $('params').reset();
  for (const [k,v] of Object.entries(options)) $('params').elements.namedItem(k).value = v;
  $('options').showModal();
};
$('params').onsubmit = () => {
  options = {};
  for (const [k,v] of new FormData($('params'))) if (v.trim()) options[k] = k === 'system' ? v : Number(v);
};
function controls() {
  const busy = !!controller;
  for (const id of ['new','history','settings','thinking']) $(id).disabled = busy;
  $('send').hidden = busy; $('send').disabled = !!loading;
  $('stop').hidden = !busy;
}
function image(file) {
  const img = el('img'); img.alt = file.name; img.src = file.url; img.onload = bottom; return img;
}
function attachments() {
  $('files').replaceChildren();
  for (const file of pending) {
    const b = el('button',file.name+' ×'); b.title = 'Remove '+file.name;
    if (file.url) b.prepend(image(file));
    b.onclick = () => {pending.splice(pending.indexOf(file),1); attachments();};
    $('files').append(b);
  }
}
function addFiles(files) {
  for (const file of files) {
    const img = file.type.startsWith('image/');
    if (!img && !file.type.startsWith('text/') && !/\.(txt|md|py|js|ts|json|ya?ml|csv|c|h|cpp|rs|go|sh|sql|html|css|xml|log|ini|toml)$/i.test(file.name)) {
      notice('Unsupported file: '+file.name); continue;
    }
    const batch = pending, reader = new FileReader();
    loading++; controls();
    reader.onload = () => {
      if (batch !== pending) return;
      pending.push({name:file.name,[img?'url':'text']:reader.result}); attachments();
    };
    reader.onerror = () => notice('Cannot read '+file.name);
    reader.onloadend = () => {loading--; controls();};
    if (img) reader.readAsDataURL(file); else reader.readAsText(file);
  }
}
$('attach').onclick = () => $('file').click();
$('file').onchange = e => {addFiles(e.target.files); e.target.value = '';};
input.onpaste = e => {if (e.clipboardData?.files.length) {e.preventDefault(); addFiles(e.clipboardData.files);}};
function wireMessage(m) {
  if (m.role === 'assistant') return {role:m.role,content:m.content};
  const text = [...m.files.filter(f => !f.url).map(f => `--- ${f.name} ---\n${f.text}`),m.content].filter(Boolean).join('\n\n');
  const images = m.files.filter(f => f.url).map(f => ({type:'image_url',image_url:{url:f.url}}));
  return {role:m.role,content:images.length ? [{type:'text',text},...images] : text};
}
function showUser(m) {
  const block = el('article',null,'user');
  for (const f of m.files) {
    if (f.url) block.append(image(f));
    else {
      const details = el('details'); details.append(el('summary',f.name),el('div',f.text)); block.append(details);
    }
  }
  block.append(m.content); thread.append(block);
}
function showAssistant(m) {
  const block = el('article',null,'assistant'), thought = el('details'), summary = el('summary','Thinking…');
  const reasoning = el('div'), answer = el('div',null,'answer'), actions = el('div',null,'actions row');
  const render = markdown(answer);
  thought.hidden = true; thought.open = true; thought.append(summary,reasoning);
  block.append(el('div','Shifter','author'),thought,answer,actions); thread.append(block);
  const thoughtText = document.createTextNode(''); reasoning.append(thoughtText);
  let collapsed = false;
  return (text, reason, done) => {
    if (reason) {thought.hidden = false; thoughtText.appendData(reason);}
    if ((text || done) && !collapsed) {thought.open = false; collapsed = true;}
    if (text || done) render(text,done);
    if (!done) return;
    summary.textContent = ['Reasoning',m.thoughtTime,m.reasonTokens && `${m.reasonTokens} tokens`].filter(Boolean).join(' · ');
    if (!m.content && !m.error) answer.textContent = 'No visible answer';
    if (m.error) actions.append(el('span',m.error,'error'));
    if (m.content) actions.append(copyButton(() => m.content));
    if (m === messages.at(-1)) {
      const retry = el('button','Retry','retry');
      retry.onclick = () => {
        if (controller || m !== messages.at(-1)) return;
        messages.pop(); block.remove(); generate();
      };
      actions.append(retry);
    }
    if (m.metrics) actions.append(el('small',m.metrics));
  };
}
function context() {
  const count = messages.at(-1)?.context;
  set('context', count && capacity ? percent(count,capacity) : '');
  $('context').style.color = category(count/capacity);
  $('context').title = `Last completed request: ${count || 0} / ${capacity} tokens`;
}
function send() {
  const text = input.value.trim();
  if (controller || loading || (!text && !pending.length)) return;
  const m = {role:'user',content:text,files:pending};
  pending = []; attachments(); input.value = ''; autosize();
  $('welcome').hidden = true; thread.querySelector('.retry')?.remove();
  messages.push(m); showUser(m); generate();
}
$('send').onclick = send;
$('stop').onclick = () => controller?.abort();
async function* events(response) {
  const stream = response.body.pipeThrough(new TextDecoderStream());
  const reader = stream.getReader();
  let buffer = '';
  try {
    for (;;) {
      const {done,value} = await reader.read();
      if (done) return;
      buffer += value;
      let i;
      while ((i = buffer.indexOf('\n')) !== -1) {
        const line = buffer.slice(0,i).trim(); buffer = buffer.slice(i+1);
        if (!line.startsWith('data:')) continue;
        const data = line.slice(5).trim();
        if (data === '[DONE]') return;
        yield JSON.parse(data);
      }
    }
  } finally {reader.releaseLock();}
}
async function generate() {
  controller = new AbortController(); controls(); follow = true; state('Waiting'); notice('');
  const m = {role:'assistant',content:'',reason:''};
  const display = showAssistant(m); bottom();
  let text = '', reason = '', timer, first, thinkStart, thinkEnd, usage, timings, finish;
  function flush(done) {
    timer = null; display(text,reason,done); text = reason = '';
    if (!document.hidden) bottom();
  }
  try {
    if (!model) await connect();
    if (!model) throw Error('Model unavailable');
    const {system,...config} = options;
    const turns = messages.filter(x => x.role === 'user' || x.content).map(wireMessage);
    if (system) turns.unshift({role:'system',content:system});
    if ($('thinking').value) config.enable_thinking = $('thinking').value === 'on';
    const start = performance.now();
    const res = await fetch('/v1/chat/completions',{method:'POST',signal:controller.signal,
      headers:{'Content-Type':'application/json'},body:JSON.stringify({...config,model,messages:turns,stream:true})});
    if (!res.ok) throw Error(`HTTP ${res.status}: ${(await res.text()).slice(0,240)}`);
    for await (const event of events(res)) {
      if (event.error) throw Error(event.error.message || 'Stream failed');
      const p = event.prefill;
      if (p) {
        state('Prefilling'); notice(`${p.done}/${p.total} · ${p.percent}% · ${p.tok_s} tok/s`+(p.eta_s>0?` · ETA ${p.eta_s}s`:'')); continue;
      }
      usage = event.usage || usage; timings = event.timings || timings;
      const choice = event.choices?.[0], delta = choice?.delta;
      finish = choice?.finish_reason || finish;
      if (!delta?.content && !delta?.reasoning_content) continue;
      const now = performance.now();
      if (first == null) {first = now; notice('');}
      if (delta.reasoning_content) {
        if (!thinkStart) {thinkStart = now; state('Thinking');}
        m.reason += delta.reasoning_content; reason += delta.reasoning_content;
      }
      if (delta.content) {
        if (!thinkEnd) {thinkEnd = now; state('Generating');}
        m.content += delta.content; text += delta.content;
      }
      if (!timer) timer = setTimeout(() => flush(false),80);
    }
    if (!finish) throw Error('Stream interrupted');
    const end = performance.now();
    const metrics = [];
    if (thinkStart) m.thoughtTime = seconds(((thinkEnd || end)-thinkStart)/1000);
    if (usage) {
      m.reasonTokens = usage.completion_tokens_details?.reasoning_tokens;
      m.context = timings ? timings.cache_n + timings.prompt_n + usage.completion_tokens : usage.total_tokens;
      if (timings?.predicted_ms > 0) metrics.push(`${(1000*usage.completion_tokens/timings.predicted_ms).toFixed(1)} tok/s`);
      metrics.push(`${usage.completion_tokens} tokens`);
    }
    if (first) metrics.push('TTFT '+seconds((first-start)/1000));
    metrics.push(seconds((end-start)/1000));
    if (finish !== 'stop') metrics.push(finish);
    m.metrics = metrics.join(' · ');
  } catch (e) {
    m.error = controller.signal.aborted ? 'Stopped' : e.message;
  } finally {
    clearTimeout(timer); messages.push(m); flush(true); context();
    controller = null; controls(); state(model?'Ready':'Offline',!model); notice(''); focusInput();
    if (savedId != null) saveChat().catch(storageError);
  }
}

// Persistence is explicit. List keys and titles only; load attachments on demand.
let database;
function db() {
  if (!database) database = new Promise((resolve,reject) => {
    const request = indexedDB.open('shifter-chats',1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore('chats'); request.result.createObjectStore('titles');
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  return database;
}
function storageError() {notice('Browser storage unavailable or full. Changes not saved.'); $('library').close();}
async function store(id, data) {
  const database = await db();
  await new Promise((resolve,reject) => {
    const tx = database.transaction(['chats','titles'],'readwrite');
    tx.oncomplete = resolve; tx.onabort = reject;
    const chats = tx.objectStore('chats'), titles = tx.objectStore('titles');
    if (!data) {chats.delete(id); titles.delete(id); return;}
    chats.put(data,id); titles.put(data[0].content.slice(0,64) || 'Attachment',id);
  });
}
async function saveChat() {
  if (!messages.length) return;
  const data = messages, id = savedId ?? Date.now();
  await store(id,data);
  if (data === messages) {savedId = id; set('hint','Saved in this browser · Local history');}
}
function load(data,id) {
  if (controller) return;
  savedId = id; messages = data; thread.replaceChildren();
  set('hint', id != null ? 'Saved in this browser · Local history' : 'Enter to send · Shift + Enter for a new line');
  $('welcome').hidden = !!messages.length; follow = true;
  for (const m of messages) {
    if (m.role === 'user') showUser(m);
    else showAssistant(m)(m.content,m.reason,true);
  }
  pending = []; attachments(); input.value = ''; autosize(); context(); notice('');
  $('library').close(); bottom(); focusInput();
}
function discard() {
  return !(input.value || pending.length || (savedId == null && messages.length)) || confirm('Discard unsaved messages and drafts?');
}
$('new').onclick = () => {if (discard()) load([],null);};
$('close').onclick = () => $('library').close();
$('save').onclick = () => saveChat().then(listChats).catch(storageError);
async function listChats() {
  $('save').disabled = !messages.length || savedId != null;
  set('save',savedId == null?'Save current chat':'Current chat saved');
  $('saved').replaceChildren();
  const database = await db();
  const request = database.transaction('titles').objectStore('titles').openCursor(null,'prev');
  request.onerror = storageError;
  request.onsuccess = () => {
    const cursor = request.result;
    if (!cursor) return;
    const id = cursor.key;
    const row = el('div',null,'row'), open = el('button',cursor.value), remove = el('button','Delete');
    open.onclick = () => {
      if (!discard()) return;
      const get = database.transaction('chats').objectStore('chats').get(id);
      get.onsuccess = () => {if (get.result) load(get.result,id);}; get.onerror = storageError;
    };
    remove.onclick = async () => {
      if (!confirm('Delete this saved chat?')) return;
      try {
        await store(id,null);
        if (id === savedId) {savedId = null; set('hint','No longer saved');}
        await listChats();
      } catch {storageError();}
    };
    row.append(open,remove); $('saved').append(row); cursor.continue();
  };
}
$('history').onclick = () => {$('library').showModal(); listChats().catch(storageError);};
