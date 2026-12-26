// Small streaming Markdown subset. Untrusted text never becomes HTML, URLs or CSS.
function copyButton(text) {
  const button = el('button','Copy');
  button.onclick = async () => {
    try {await navigator.clipboard.writeText(text()); button.textContent = 'Copied';}
    catch {button.textContent = 'Clipboard unavailable';}
    setTimeout(() => button.textContent = 'Copy',1800);
  };
  return button;
}
function inline(node, text) {
  const tokens = /`([^`]+)`|\*\*([^*]+)\*\*|\*([^*]+)\*/g;
  let start = 0;
  for (const match of text.matchAll(tokens)) {
    node.append(text.slice(start,match.index),el(match[1]?'code':match[2]?'strong':'em',match[1] || match[2] || match[3]));
    start = match.index + match[0].length;
  }
  node.append(text.slice(start));
}
function highlight(pre, line) {
  if (line.length > 1500) {pre.append(line); return;}
  const syntax = /("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(\/\/.*|# .*)|\b(?:def|return|var|function|const|let|if|else|elif|for|while|in|import|from|class|public|private|int|void|bool|float|double|auto|using|include|struct|fn|async|await|true|false|null|True|False|None|try|except|catch|new|break|continue)\b/g;
  let start = 0;
  for (const m of line.matchAll(syntax)) {
    pre.append(line.slice(start,m.index),el('span',m[0],m[1]?'str':m[2]?'comment':'kw'));
    start = m.index + m[0].length;
  }
  pre.append(line.slice(start));
}
function markdown(root) {
  let partial = '', pre, list, table, candidate, preview;
  const cells = s => s.trim().replace(/^\||\|$/g,'').split('|').map(v => v.trim());
  function row(text, tag) {
    const tr = table.insertRow();
    for (const value of cells(text)) {
      const cell = el(tag); inline(cell,value); tr.append(cell);
    }
  }
  function commit(text, newline) {
    const fence = /^\s*```(.*)$/.exec(text);
    if (fence) {
      list = table = candidate = null;
      if (pre) {pre = null; return;}
      const block = el('div',null,'code'), bar = el('div',null,'row');
      const code = el('pre');
      const copy = copyButton(() => code.textContent); copy.className = 'push';
      bar.append(el('small',fence[1].trim() || 'code'),copy);
      block.append(bar,code); root.append(block); pre = code; return;
    }
    if (pre) {highlight(pre,text+newline); return;}
    if (candidate && text.includes('|') && cells(text).every(v => /^:?-{3,}:?$/.test(v))) {
      const wrapper = el('div',null,'table'); table = el('table'); wrapper.append(table);
      candidate.node.replaceWith(wrapper); row(candidate.text,'th'); candidate = null; return;
    }
    candidate = null;
    if (table && text.includes('|')) {row(text,'td'); return;}
    table = null;
    const bullet = /^\s*([-*+]|\d+\.)\s+(.+)/.exec(text);
    if (bullet) {
      const kind = bullet[1].endsWith('.')?'ol':'ul';
      if (list?.localName !== kind) {list = el(kind); root.append(list);}
      const li = el('li'); inline(li,bullet[2]); list.append(li); return;
    }
    list = null;
    const title = /^(#{1,6})\s+(.+)/.exec(text);
    const node = el(title ? title[1].length > 2 ? 'h3':'h2' : 'div');
    if (!text.trim()) node.className = 'gap';
    inline(node,title ? title[2] : text); root.append(node);
    if (text.includes('|')) candidate = {node,text};
  }
  // Only process complete lines once. Append raw partial text between flushes.
  return (chunk, done = false) => {
    if (!done && !chunk.includes('\n')) {
      partial += chunk;
      if (!preview) {preview = document.createTextNode(''); (pre || root).append(preview);}
      preview.appendData(chunk); return;
    }
    preview?.remove(); preview = null;
    const lines = (partial+chunk).split('\n'); partial = lines.pop();
    for (const line of lines) commit(line.replace(/\r$/,''),'\n');
    if (done && partial) commit(partial,'');
    else if (partial) {preview = document.createTextNode(partial); (pre || root).append(preview);}
  };
}
