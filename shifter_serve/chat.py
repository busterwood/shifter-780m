"""Minimal single-window chat UI served at /chat (no history, no tools)."""


def chat_html():
    """Minimal single-window chat UI (no history, no tools) on /chat."""
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover, interactive-widget=resizes-content">
<title>shifter-780m \u00b7 chat</title>
<style>
:root{--bg:#0a0c0f;--panel:#12151b;--panel2:#181d25;--border:#222937;--border2:#2d3646;
--fg:#e8ecf2;--dim:#8b95a5;--dim2:#5b6575;--green:#4ade80;--blue:#60a5fa;--amber:#fbbf24;
--red:#f87171;--violet:#a78bfa;--cyan:#22d3ee}
*{box-sizing:border-box}
body{margin:0;height:var(--app-h,100vh);height:var(--app-h,100dvh);display:flex;flex-direction:column;
background:var(--bg);color:var(--fg);
font:14px/1.55 Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-font-smoothing:antialiased}
header{flex:none;border-bottom:1px solid var(--border);background:rgba(10,12,15,.75);backdrop-filter:blur(10px);z-index:5}
.bar{display:flex;align-items:center;gap:12px;padding:12px 20px;max-width:860px;margin:0 auto}
.brand{font-size:15px;font-weight:700;letter-spacing:.02em;white-space:nowrap}
.brand b{color:var(--green)}
.pill{display:inline-flex;align-items:center;gap:7px;padding:4px 12px;border-radius:999px;
border:1px solid var(--border2);background:var(--panel);font-size:12px;color:var(--dim);white-space:nowrap}
.pill .dot{width:7px;height:7px;border-radius:50%;background:var(--dim2)}
.pill.on{color:var(--green);border-color:rgba(74,222,128,.35);background:rgba(74,222,128,.08)}
.pill.on .dot{background:var(--green);box-shadow:0 0 8px rgba(74,222,128,.8);animation:pulse 1.6s infinite}
@keyframes pulse{50%{opacity:.45}}
a{color:var(--blue);text-decoration:none}
a.pill:hover{text-decoration:none;border-color:var(--dim2)}
button{font:inherit;cursor:pointer;border-radius:9px;border:1px solid var(--border2);
background:var(--panel2);color:var(--fg);padding:7px 14px}
button:hover{border-color:var(--dim2)}
button:disabled{opacity:.45;cursor:default}
button.primary{background:rgba(74,222,128,.12);border-color:rgba(74,222,128,.4);color:var(--green);font-weight:600}
main{flex:1;overflow-y:auto;overscroll-behavior:contain;padding:18px 20px 8px;
display:flex;flex-direction:column}
/* margin-top:auto pins the thread to the bottom: the conversation grows upwards,
   right over the composer; auto margins collapse to 0 once it overflows, so
   scrolling up through history still works. */
.thread{max-width:860px;width:100%;margin:auto auto 0;display:flex;flex-direction:column;gap:14px}
.empty{color:var(--dim2);text-align:center;margin-top:18vh;font-size:14px}
.empty b{color:var(--dim)}
.msg{max-width:85%;padding:10px 14px;border-radius:14px}
.msg .body{white-space:pre-wrap;overflow-wrap:anywhere}
.msg.user{align-self:flex-end;background:rgba(96,165,250,.13);border:1px solid rgba(96,165,250,.3);border-bottom-right-radius:4px}
.msg.assistant{align-self:flex-start;background:var(--panel);border:1px solid var(--border);border-bottom-left-radius:4px}
.msg .who{font-size:10.5px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim2);margin-bottom:4px}
.msg.assistant .who{color:var(--dim)}
details.think{margin-bottom:8px;border:1px solid var(--border);border-radius:9px;background:var(--panel2);
font-size:13px;color:var(--dim)}
details.think summary{cursor:pointer;padding:5px 10px;user-select:none;color:var(--dim2)}
details.think div{padding:2px 10px 8px;white-space:pre-wrap;max-height:220px;overflow-y:auto}
.err{color:var(--red)}
footer{flex:none;border-top:1px solid var(--border);background:rgba(10,12,15,.75);backdrop-filter:blur(10px);
padding:10px 20px calc(16px + env(safe-area-inset-bottom))}
.composer{max-width:860px;margin:0 auto;display:flex;gap:10px;align-items:flex-end}
textarea{flex:1;resize:none;background:var(--panel);border:1px solid var(--border2);border-radius:12px;
color:var(--fg);font:inherit;font-size:16px;padding:10px 14px;max-height:180px;min-height:42px;outline:none}
textarea:focus{border-color:var(--green)}
.status{max-width:860px;margin:0 auto 8px;color:var(--dim);font-size:12px;min-height:16px;
font-variant-numeric:tabular-nums}
.status b{color:var(--fg);font-weight:600}
.attach{max-width:860px;margin:0 auto 8px;display:flex;gap:8px;flex-wrap:wrap}
.attach .item{display:flex;align-items:center;gap:7px;background:var(--panel);
border:1px solid var(--border2);border-radius:9px;padding:4px 9px;font-size:12px;color:var(--dim)}
.attach .item img{width:44px;height:44px;object-fit:cover;border-radius:6px}
.attach .x{cursor:pointer;color:var(--dim2);padding:0 2px;font-size:13px}
.attach .x:hover{color:var(--red)}
.msg img.att{max-width:220px;max-height:220px;border-radius:9px;display:block;margin-bottom:6px}
</style>
</head>
<body>
<header>
  <div class="bar">
    <div class="brand">\u26a1 shifter<b>-780m</b> \u00b7 chat</div>
    <span class="pill"><span class="dot"></span><span id="model">\u2026</span></span>
    <span style="margin-left:auto;display:flex;gap:10px;align-items:center">
      <span class="pill" id="state"><span class="dot"></span><span id="state-text">idle</span></span>
      <button id="clear" title="clear conversation">clear</button>
      <a class="pill" href="/">dashboard</a>
    </span>
  </div>
</header>
<main id="main">
  <div class="thread" id="thread">
    <div class="empty" id="empty">ask anything \u2014 <b>Enter</b> to send, <b>Shift+Enter</b> for a new line</div>
  </div>
</main>
<footer>
  <div class="status" id="status"></div>
  <div class="attach" id="attach"></div>
  <div class="composer">
    <button id="attach-btn" title="attach image or text file">\ud83d\udcce</button>
    <input type="file" id="file" multiple hidden>
    <textarea id="input" rows="1" placeholder="Message\u2026"></textarea>
    <button id="send" class="primary">send</button>
    <button id="stop" style="display:none">stop</button>
  </div>
</footer>
<script>
const $=id=>document.getElementById(id);
const thread=$("thread"),input=$("input"),sendBtn=$("send"),stopBtn=$("stop"),statusEl=$("status");
let MODEL="",busy=false,ctrl=null;
const msgs=[];
fetch("/v1/models").then(r=>r.json()).then(d=>{
  MODEL=(d.data||[{}])[0].id||"local";$("model").textContent=MODEL;
}).catch(()=>{$("model").textContent="offline";});
const esc=s=>s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
function scrollBottom(){const m=$("main");m.scrollTop=m.scrollHeight;}
function addMsg(role){
  const e=document.createElement("div");
  e.className="msg "+role;
  e.innerHTML=`<div class="who">${role}</div><div class="body"></div>`;
  thread.appendChild(e);scrollBottom();
  return e.querySelector(".body");
}
function addThink(body){
  const d=document.createElement("details");
  d.className="think";d.open=true;
  d.innerHTML="<summary>reasoning</summary><div></div>";
  body.parentNode.insertBefore(d,body);
  return d;
}
function setState(on,text){
  $("state").className="pill"+(on?" on":"");
  $("state-text").textContent=text;
}
function setBusy(b){
  busy=b;
  sendBtn.disabled=b;
  stopBtn.style.display=b?"":"none";
  if(!b){statusEl.textContent="";setState(false,"idle");}
}
function autosize(){input.style.height="auto";input.style.height=Math.min(180,input.scrollHeight)+"px";}
input.addEventListener("input",autosize);
// Mobile: the virtual keyboard overlays or resizes the visual viewport. Match the
// app height to the visible area (--app-h) so the composer rides just above the
// keyboard and slides back down when it closes, instead of being pushed off-screen.
const vv=window.visualViewport;
function fitApp(){
  const h=vv?Math.round(vv.height):window.innerHeight;
  document.documentElement.style.setProperty("--app-h",h+"px");
  scrollBottom();
}
if(vv){vv.addEventListener("resize",fitApp);vv.addEventListener("scroll",fitApp);}
window.addEventListener("resize",fitApp);
fitApp();
input.addEventListener("keydown",e=>{
  if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();send();}
});
// Attachments: images go as image_url data URLs, text files are inlined into the message.
const attachEl=$("attach"),fileInput=$("file");
const pending=[];
const TEXT_RE=/\\.(txt|md|py|js|ts|json|ya?ml|csv|c|h|cpp|rs|go|sh|sql|html|css|xml|log|ini|toml)$/i;
function renderAttach(){
  attachEl.innerHTML="";
  pending.forEach((a,i)=>{
    const d=document.createElement("div");d.className="item";
    if(a.kind==="image"){
      const im=document.createElement("img");im.src=a.dataUrl;d.appendChild(im);
    }
    const s=document.createElement("span");s.textContent=a.name;d.appendChild(s);
    const x=document.createElement("span");x.className="x";x.textContent="\u2715";
    x.onclick=()=>{pending.splice(i,1);renderAttach();};
    d.appendChild(x);attachEl.appendChild(d);
  });
}
function addFiles(files){
  for(const f of files){
    if(f.type.startsWith("image/")){
      const r=new FileReader();
      r.onload=()=>{pending.push({kind:"image",name:f.name,dataUrl:r.result});renderAttach();};
      r.readAsDataURL(f);
    }else if(f.type.startsWith("text/")||TEXT_RE.test(f.name)){
      const r=new FileReader();
      r.onload=()=>{pending.push({kind:"text",name:f.name,text:String(r.result)});renderAttach();};
      r.readAsText(f);
    }else{
      alert("unsupported file: "+f.name);
    }
  }
}
$("attach-btn").onclick=()=>fileInput.click();
fileInput.onchange=()=>{addFiles(fileInput.files);fileInput.value="";};
input.addEventListener("paste",e=>{
  const fs=[...(e.clipboardData&&e.clipboardData.files)||[]];
  if(fs.length){e.preventDefault();addFiles(fs);}
});
$("clear").onclick=()=>{
  if(busy)return;
  msgs.length=0;
  thread.querySelectorAll(".msg").forEach(e=>e.remove());
  $("empty").style.display="";
};
stopBtn.onclick=()=>{if(ctrl)ctrl.abort();};
async function send(){
  const text=input.value.trim();
  if((!text&&!pending.length)||busy)return;
  input.value="";autosize();input.focus();
  $("empty").style.display="none";
  const atts=pending.splice(0);renderAttach();
  const textParts=atts.filter(a=>a.kind==="text").map(a=>`--- ${a.name} ---\\n${a.text}`);
  const fullText=[...textParts,text].filter(Boolean).join("\\n\\n");
  const imgs=atts.filter(a=>a.kind==="image");
  const ub=addMsg("user");
  for(const a of imgs){
    const im=document.createElement("img");im.className="att";im.src=a.dataUrl;
    ub.appendChild(im);
  }
  ub.textContent=fullText;
  msgs.push({role:"user",content:imgs.length
    ?[{type:"text",text:fullText},...imgs.map(a=>({type:"image_url",image_url:{url:a.dataUrl}}))]
    :fullText});
  const body=addMsg("assistant");
  setBusy(true);setState(true,"waiting\u2026");
  ctrl=new AbortController();
  let content="",reasoning="",think=null,decodeT0=0,tokCount=0;
  try{
    const res=await fetch("/v1/chat/completions",{method:"POST",
      headers:{"Content-Type":"application/json"},
      signal:ctrl.signal,
      body:JSON.stringify({model:MODEL,messages:msgs,stream:true})});
    if(!res.ok){const t=await res.text();throw new Error("HTTP "+res.status+": "+t.slice(0,200));}
    const reader=res.body.getReader(),dec=new TextDecoder();
    let buf="";
    for(;;){
      const {done,value}=await reader.read();
      if(done)break;
      buf+=dec.decode(value,{stream:true});
      let i;
      while((i=buf.indexOf("\\n\\n"))>=0){
        const block=buf.slice(0,i);buf=buf.slice(i+2);
        for(const line of block.split("\\n")){
          if(!line.startsWith("data: "))continue;
          const payload=line.slice(6).trim();
          if(!payload||payload==="[DONE]")continue;
          let ev;try{ev=JSON.parse(payload);}catch(e){continue;}
          const p=ev.prefill;
          if(p){
            setState(true,"prefill");
            statusEl.innerHTML=`prefill <b>${p.done}</b>/${p.total} tok \u00b7 <b>${p.percent}%</b> \u00b7 ${p.tok_s} tok/s`+(p.eta_s>0?` \u00b7 ETA ${p.eta_s}s`:"");
            scrollBottom();continue;
          }
          const d=((ev.choices||[])[0]||{}).delta||{};
          if(d.reasoning_content){
            if(!think)think=addThink(body);
            reasoning+=d.reasoning_content;
            think.querySelector("div").textContent=reasoning;
            setState(true,"thinking");
            scrollBottom();
          }
          if(d.content){
            if(!decodeT0)decodeT0=performance.now();
            content+=d.content;tokCount++;
            body.textContent=content;
            setState(true,"generating");
            const dt=(performance.now()-decodeT0)/1000;
            statusEl.innerHTML=dt>0.5?`<b>${(tokCount/dt).toFixed(1)}</b> tok/s`:"";
            scrollBottom();
          }
        }
      }
    }
    if(!content)body.textContent=reasoning?"(no visible answer \u2014 see reasoning)":"(empty response)";
    if(think)think.open=false;
    msgs.push({role:"assistant",content});
  }catch(e){
    if(e.name==="AbortError"){
      if(content)msgs.push({role:"assistant",content});
      if(!content&&!reasoning)body.textContent="(stopped)";
    }else{
      body.innerHTML=`<span class="err">error: ${esc(e.message)}</span>`;
    }
  }finally{
    ctrl=null;setBusy(false);
    if(!matchMedia("(pointer:coarse)").matches)input.focus();
  }
}
sendBtn.onclick=send;
// Don't pop the onscreen keyboard the instant the page loads on phones.
if(!matchMedia("(pointer:coarse)").matches)input.focus();
</script>
</body>
</html>"""


