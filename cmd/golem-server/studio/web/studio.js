// The studio's shell: the families, their models, downloads, and what holds
// the card. Tabs register themselves with registerTab and send requests with
// withModel; the server loads the model a request names.

const families = [
  ["chat", "Chat"], ["image", "Pictures"], ["video", "Video"], ["talk", "Talking head"],
  ["music", "Music"], ["speech", "Speech"], ["listen", "Transcribe"], ["embed", "Embeddings"],
  ["decide", "Decisions"],
];

const state = {
  entries: [], downloadsAllowed: false, root: "",
  child: { state: "stopped" }, busy: { why: "" }, downloads: {}, family: null, tabs: {},
  chosen: JSON.parse(localStorage.getItem("golem.chosen") || "{}"),
};
const listeners = {};

export async function api(path, opts = {}) {
  const init = { method: opts.method || (opts.body !== undefined ? "POST" : "GET"), headers: {} };
  if (opts.body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(opts.body);
  }
  const resp = await fetch(path, init);
  if (!resp.ok) {
    let msg = `${resp.status} ${resp.statusText}`;
    try { msg = (await resp.json()).error.message || msg; } catch {}
    const err = new Error(msg);
    err.status = resp.status;
    throw err;
  }
  return resp;
}

export function onEvent(kind, fn) { (listeners[kind] ||= []).push(fn); }

export function registerTab(tab) {
  state.tabs[tab.family] = tab;
  if (state.entries.length) render();
}

// The entry chosen for a family, or the first one on disk.
export function chosenModel(family) {
  const of = shelfOf(family);
  const id = state.chosen[family];
  return of.find((e) => e.id === id && e.status.present) || of.find((e) => e.status.present) || null;
}

export function withModel(family, body) {
  const e = chosenModel(family);
  return e ? { ...body, model: e.id } : body;
}

export function downloadBlob(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

const $ = (id) => document.getElementById(id);
function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) n.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat(Infinity)) if (k !== null && k !== undefined && k !== false) n.append(k);
  return n;
}
const gb = (bytes) => bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`;
const size = (e) => e.files.reduce((n, f) => n + f.size, 0);
const nameOf = (id) => (state.entries.find((e) => e.id === id) || { name: id }).name;

async function loadCatalog() {
  const c = await (await api("/studio/api/catalog")).json();
  state.entries = c.entries;
  state.downloadsAllowed = c.downloads_allowed;
  state.root = c.root;
  if (!state.family) {
    const loaded = state.entries.find((e) => e.id === state.child.id);
    const asked = families.some(([f]) => f === location.hash.slice(1)) && location.hash.slice(1);
    state.family = asked || (loaded && loaded.family) || "chat";
  }
  render();
}

function render() {
  renderFamilies();
  renderShelf();
  renderWork();
}

function renderFamilies() {
  const nav = $("families");
  nav.replaceChildren(...families
    .filter(([f]) => state.tabs[f] || state.entries.some((e) => e.family === f))
    .map(([f, label]) => {
      const live = state.child.state === "ready" && state.entries.some((e) => e.id === state.child.id && e.family === f);
      return el("button", {
        "aria-current": f === state.family ? "page" : null,
        onclick: () => { state.family = f; location.hash = f; render(); },
      }, label, live ? el("span", { class: "live", title: "In the card" }, "●") : null);
    }));
}

// The families whose model card lists other families' entries too: a
// decision is answered by Laya or by a chat model.
const alsoServes = { decide: ["chat"] };
const shelfOf = (family) => state.entries.filter((e) => e.family === family || (alsoServes[family] || []).includes(e.family));

function renderShelf() {
  const of = shelfOf(state.family);
  const chosen = chosenModel(state.family);
  $("shelf").replaceChildren(...of.map((e) => modelRow(e, chosen && chosen.id === e.id)));
  if (!of.length) $("shelf").replaceChildren(el("p", { class: "empty" }, "No model of this family in the catalogue."));
  // Folded, the card says which model runs and whether it is in the card;
  // it opens by itself when nothing of the family is on disk.
  const loaded = chosen && state.child.id === chosen.id && state.child.state === "ready";
  $("chosen").replaceChildren(chosen ? el("span", {}, chosen.name, el("small", {}, loaded ? " · in the card" : " · on disk"))
    : el("span", { class: "absent" }, "none on disk"));
  const card = $("model-card");
  if (card.dataset.family !== state.family) {
    card.dataset.family = state.family;
    card.open = !chosen;
  }
}

function modelRow(e, chosen) {
  const d = state.downloads[e.id];
  const present = e.status.present;
  const loaded = state.child.id === e.id && state.child.state === "ready";
  const where = e.card_gb ? `, ${e.card_gb} GB on the card` : e.family === "embed" ? ", runs on the processor" : "";
  const about = el("div", { class: "about" }, `${gb(size(e))}${where}.`, e.notes ? ` ${e.notes}.` : "",
    e.licence && e.licence.url ? [" ", el("a", { href: e.licence.url, target: "_blank", rel: "noreferrer" }, e.licence.name || "Licence"), "."] : null);
  const acts = el("div", { class: "acts" });
  const note = [];
  if (present) {
    acts.append(loaded ? el("span", { class: "present" }, "In the card")
      : el("button", { class: "quiet", onclick: () => warm(e) }, "Warm up"));
    acts.append(el("button", { class: "quiet", onclick: (ev) => verify(e, ev.target) }, "Verify"));
  } else if (d && (d.state === "running" || d.state === "queued")) {
    acts.append(el("button", { class: "quiet", onclick: () => api(`/studio/api/download/${e.id}`, { method: "DELETE" }) }, "Cancel"));
  } else if (state.downloadsAllowed && !e.id.startsWith("found:")) {
    const rest = e.status.missing_bytes - (e.status.cached_bytes || 0);
    acts.append(el("button", { class: "act", onclick: () => download(e) }, rest > 0 ? `Download ${gb(rest)}` : "Link from the cache"));
  }
  if (!present && e.status.cached_files) {
    note.push(el("div", { class: "note" }, `${e.status.cached_files === 1 ? "One file" : `${e.status.cached_files} files`} (${gb(e.status.cached_bytes)}) already in the Hugging Face cache, linked instead of downloaded.`));
  }
  if (d && d.state === "running") {
    note.push(el("progress", { max: d.total || 1, value: d.done }),
      el("div", { class: "note" }, `${gb(d.done)} of ${gb(d.total)}`, d.rate ? `, ${gb(d.rate)}/s, ${eta(d)} left` : ""));
  } else if (d && d.state === "queued") {
    note.push(el("div", { class: "note" }, "Waiting for the download before it."));
  } else if (d && d.state === "failed" && !present) {
    note.push(el("div", { class: "note bad" }, d.error,
      d.licence_url ? [" Accept the licence on ", el("a", { href: d.licence_url, target: "_blank", rel: "noreferrer" }, "its page"),
        ", set HF_TOKEN in the server's environment, and download again."] : null));
  }
  if (!present && !state.downloadsAllowed) {
    note.push(el("div", { class: "note" }, "Downloads are off on this server. Put these files in ", el("code", {}, state.root), ": ",
      ...e.status.missing.map((m, i) => [i ? ", " : "", el("code", {}, m)])));
  }
  if (state.child.id === e.id && state.child.state === "failed") {
    note.push(el("div", { class: "note bad" }, `It did not start: ${state.child.error}. `,
      el("a", { href: "#", onclick: (ev) => { ev.preventDefault(); showLog(); } }, "Show the log")));
  }
  return el("div", { class: "model" },
    el("input", { type: "radio", name: "model", "aria-label": e.name, checked: chosen, disabled: !present,
      onchange: () => { state.chosen[state.family] = e.id; localStorage.setItem("golem.chosen", JSON.stringify(state.chosen)); render(); } }),
    el("div", {}, el("div", { class: "name" }, e.name), about), acts, note);
}

function eta(d) {
  const s = (d.total - d.done) / d.rate;
  return s > 3600 ? `${(s / 3600).toFixed(1)} h` : s > 60 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`;
}

// renderWork gives the family's tab the three places of the frame: the
// output in the centre, the bar under it (the prompt and the button that
// runs), and the settings column, whose first card is the model's.
function renderWork() {
  const tab = state.tabs[state.family];
  const output = $("output");
  if (output.dataset.family === state.family && output.dataset.mounted === String(!!tab)) return;
  output.dataset.family = state.family;
  output.dataset.mounted = String(!!tab);
  const settings = $("settings");
  for (const n of [...settings.children]) if (n.id !== "model-card") n.remove();
  output.replaceChildren();
  $("bar").replaceChildren();
  if (tab) tab.mount({ output, bar: $("bar"), settings });
  else output.append(el("p", { class: "empty" }, "This family has no tab yet; its models are served by the API."));
}

// card is a card of the settings column; folded starts closed.
export function card(title, ...kids) {
  return el("details", { class: "card", open: true }, el("summary", {}, el("span", { class: "card-title" }, title)), el("div", { class: "card-body" }, ...kids));
}
export function folded(title, ...kids) {
  const c = card(title, ...kids);
  c.open = false;
  return c;
}

// choiceGrid is a grid of buttons of which one is chosen: options are
// {value, label, sub}. onChange is told the value a click chose.
export function choiceGrid(options, value, onChange) {
  const buttons = options.map((o) => el("button", { type: "button", class: "choice", "data-value": o.value },
    el("span", {}, o.label), o.sub ? el("small", {}, o.sub) : null));
  const grid = el("div", { class: "choices" }, buttons);
  const api = {
    el: grid,
    get: () => value,
    set: (v) => { value = v; for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.value === String(v))); },
  };
  for (const b of buttons) b.addEventListener("click", () => { api.set(b.dataset.value); if (onChange) onChange(value); });
  api.set(value);
  return api;
}

// field is a labelled input.
export function field(label, input) {
  return el("div", { class: "field" }, el("label", { for: input.id }, label), input);
}

// empty is the output's placeholder before anything is made.
export function empty(title, hint) {
  return el("div", { class: "placeholder" }, el("p", { class: "ph-title" }, title), hint ? el("p", {}, hint) : null);
}

async function download(e) {
  try { await api("/studio/api/download", { body: { id: e.id } }); }
  catch (err) { state.downloads[e.id] = { id: e.id, state: "failed", error: err.message }; renderShelf(); }
}

async function warm(e) {
  try { await api("/studio/api/load", { body: { id: e.id } }); }
  catch (err) { alert(err.message); }
}

async function verify(e, button) {
  button.disabled = true;
  button.textContent = "Verifying, this reads every byte";
  try {
    const r = await (await api(`/studio/api/verify/${e.id}`, { body: {} })).json();
    button.textContent = !r.ok ? "Damaged" : r.checked ? "Verified" : "No hash to check";
    button.title = r.error || (r.checked ? "" : "A file found on disk has no catalogued hash.");
  } catch (err) {
    button.textContent = "Verify";
    button.title = err.message;
    button.disabled = false;
  }
}

async function showLog() {
  const r = await (await api("/studio/api/log")).json();
  $("log-lines").textContent = r.lines.join("\n") || "The model wrote nothing.";
  $("log").showModal();
}

function renderCard() {
  const c = state.child;
  const seam = $("seam");
  seam.className = "seam";
  $("stop").hidden = !(c.state === "ready" || c.state === "starting");
  const card = $("card");
  switch (c.state) {
    case "starting":
      seam.classList.add("loading");
      card.replaceChildren("Loading ", el("strong", {}, nameOf(c.id)), "…");
      break;
    case "ready":
      seam.classList.add("on");
      card.replaceChildren(el("strong", {}, nameOf(c.id)), ` holds the card, loaded in ${c.load_seconds.toFixed(1)} s.`);
      break;
    case "stopping":
      seam.classList.add("loading");
      card.replaceChildren("Putting ", el("strong", {}, nameOf(c.id)), " away…");
      break;
    case "failed":
      seam.classList.add("failed");
      card.replaceChildren(el("strong", {}, nameOf(c.id)), " did not start.");
      break;
    default:
      card.textContent = "The card is free.";
  }
}

// renderBusy shows a change of model waiting for the child to end work no
// request holds, such as a song, and offers to give that work up.
function renderBusy() {
  const b = state.busy, p = $("busy");
  p.hidden = !b.why;
  if (!b.why) { p.replaceChildren(); return; }
  let text, act;
  if (/running/.test(b.why)) {
    text = ["Waiting for ", el("strong", {}, nameOf(b.id)), /^1 /.test(b.why) ? " to finish a song." : ` to finish its songs (${b.why}).`];
    act = "Cancel it";
  } else if (/not fetched/.test(b.why)) {
    text = [/^1 /.test(b.why) ? "A finished song has not been fetched." : `Finished songs have not been fetched (${b.why}).`];
    act = "Drop it";
  } else {
    text = ["Waiting for ", el("strong", {}, nameOf(b.id)), `: ${b.why}.`];
    act = "Cancel it";
  }
  const btn = el("button", { class: "quiet" }, act);
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    try { await api("/studio/api/busy/cancel", { body: {} }); }
    catch (err) { p.append(el("span", { class: "error" }, ` ${err.message}`)); btn.disabled = false; }
  });
  p.replaceChildren(...text, " ", btn);
}

function listen() {
  const es = new EventSource("/studio/api/events");
  es.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.kind === "child") { state.child = ev.data; renderCard(); renderFamilies(); renderShelf(); }
    if (ev.kind === "busy") { state.busy = ev.data; renderBusy(); }
    if (ev.kind === "download") { state.downloads[ev.data.id] = ev.data; renderShelf(); }
    if (ev.kind === "catalog") loadCatalog();
    for (const fn of listeners[ev.kind] || []) fn(ev.data);
  };
}

// A link to a tab (#video) opens it, here and from the address bar.
addEventListener("hashchange", () => {
  const f = location.hash.slice(1);
  if (f !== state.family && families.some(([g]) => g === f)) { state.family = f; render(); }
});

$("stop").addEventListener("click", () => api("/studio/api/stop", { body: {} }));
listen();
loadCatalog().catch((err) => { $("shelf").replaceChildren(el("p", { class: "error" }, `The server did not answer: ${err.message}`)); });

// sse reads a streamed answer as server-sent events: {event, data}.
export async function* sse(resp) {
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let cut;
    while ((cut = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, cut);
      buf = buf.slice(cut + 2);
      let event = "message", data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (data) yield { event, data };
    }
  }
}

export { el };
