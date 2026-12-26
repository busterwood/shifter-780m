const $ = id => document.getElementById(id);
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function set(id, text) {
  const node = $(id);
  if (node.textContent !== String(text)) node.textContent = text;
}
function state(text, error = false) {
  set('state', text);
  $('state').classList.toggle('error', error);
}
const seconds = n => n == null ? '—' : `${n.toFixed(2)}s`;
const percent = (n, total) => total ? (100*n/total).toFixed(1)+'%' : '—';
const category = ratio => ratio >= .95 ? 'var(--error)' : ratio >= .8 ? 'var(--warn)' : 'var(--accent)';
