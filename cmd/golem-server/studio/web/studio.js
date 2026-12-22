// The studio's shell: the families, their models, downloads, and what holds
// the card. Tabs register themselves with registerTab and send requests with
// withModel; the server loads the model a request names.

import { listRecords, clearRecords, deleteRecord, onHistory, historyAvailable } from "./history.js";

const families = [
  ["chat", "Chat"], ["image", "Pictures"], ["video", "Video"], ["talk", "Talking head"],
  ["face", "Avatar"], ["music", "Music"], ["voice", "Voice"], ["speech", "Speech"], ["listen", "Transcribe"],
  ["embed", "Embeddings"], ["decide", "Decisions"],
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

// The child as the server last told it.
export function childState() { return state.child; }

// The entries of a family on disk.
export function entriesOf(family) {
  return state.entries.filter((e) => e.family === family && e.status.present);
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
// The child may hold several models at once, a group a client asked for.
const inCard = (id) => (state.child.members || [state.child.id]).includes(id);
const childName = (c) => (c.members && c.members.length ? c.members : [c.id]).map(nameOf).join(" + ");

async function loadCatalog() {
  const c = await (await api("/studio/api/catalog")).json();
  state.entries = c.entries;
  state.downloadsAllowed = c.downloads_allowed;
  state.root = c.root;
  if (!state.family) {
    const loaded = state.entries.find((e) => inCard(e.id));
    const asked = families.some(([f]) => f === location.hash.slice(1)) && location.hash.slice(1);
    state.family = asked || (loaded && loaded.family) || "chat";
  }
  render();
  renderCard(); // the card's names, if the child was told before the catalogue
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
      const live = state.child.state === "ready" && state.entries.some((e) => inCard(e.id) && e.family === f);
      return el("button", {
        "aria-current": f === state.family ? "page" : null,
        onclick: () => { state.family = f; location.hash = f; render(); },
      }, label, live ? el("span", { class: "live", title: "In the card", "aria-label": "in the card" }) : null);
    }));
  // On a phone the tabs scroll sideways: keep the current one in sight.
  const cur = nav.querySelector('[aria-current="page"]');
  if (cur && nav.scrollWidth > nav.clientWidth) cur.scrollIntoView({ block: "nearest", inline: "nearest" });
  edges();
}

// edges says which ends of the scrolling tab row hide more tabs.
function edges() {
  const nav = $("families");
  nav.classList.toggle("at-start", nav.scrollLeft <= 1);
  nav.classList.toggle("at-end", nav.scrollLeft + nav.clientWidth >= nav.scrollWidth - 1);
}

// Icons: drawn, one stroke, the text's colour.
const ICONS = {
  chevron: "M6 9l6 6 6-6",
  close: "M6 6l12 12M18 6L6 18",
  trash: "M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3",
  audio: "M9 18V6l10-2v12M9 18a3 3 0 1 1-6 0 3 3 0 0 1 6 0zM19 16a3 3 0 1 1-6 0 3 3 0 0 1 6 0z",
  chat: "M4 5h16v11H9l-5 4z",
  text: "M5 6h14M5 11h14M5 16h9",
  json: "M9 4c-2 0-3 1-3 3v2c0 1.5-1 3-2 3 1 0 2 1.5 2 3v2c0 2 1 3 3 3M15 4c2 0 3 1 3 3v2c0 1.5 1 3 2 3-1 0-2 1.5-2 3v2c0 2-1 3-3 3",
};
export function icon(name, cls = "icon") {
  // Parsed as HTML, an <svg> lands in the SVG namespace by itself.
  const t = document.createElement("template");
  t.innerHTML = `<svg viewBox="0 0 24 24" class="${cls}" aria-hidden="true"><path d="${ICONS[name]}"/></svg>`;
  return t.content.firstChild;
}

// The families whose model card lists other families' entries too: a
// decision is answered by Laya or by a chat model.
const alsoServes = { decide: ["chat"] };
const shelfOf = (family) => [
  ...state.entries.filter((e) => e.family === family),
  ...state.entries.filter((e) => (alsoServes[family] || []).includes(e.family)),
];

function renderShelf() {
  const of = shelfOf(state.family);
  const chosen = chosenModel(state.family);
  $("shelf").replaceChildren(...of.map((e) => modelRow(e, chosen && chosen.id === e.id)));
  if (!of.length) $("shelf").replaceChildren(el("p", { class: "empty" }, "No model of this family in the catalogue."));
  // Folded, the card says which model runs and whether it is in the card;
  // it opens by itself when nothing of the family is on disk.
  const loaded = chosen && inCard(chosen.id) && state.child.state === "ready";
  $("chosen").replaceChildren(chosen ? el("span", {}, chosen.name, el("small", {}, loaded ? " · in the card" : " · on disk"))
    : el("span", { class: "absent" }, "none on disk"));
  const card = $("model-card");
  // A tab that chains models of other families chooses them itself.
  card.hidden = !!(state.tabs[state.family] || {}).picksModels;
  if (card.dataset.family !== state.family) {
    card.dataset.family = state.family;
    card.open = !chosen;
  }
}

function modelRow(e, chosen) {
  const d = state.downloads[e.id];
  const present = e.status.present;
  const loaded = inCard(e.id) && state.child.state === "ready";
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
  if (inCard(e.id) && state.child.state === "failed") {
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
  const output = $("output"), bar = $("bar"), settings = $("settings");
  if (output.dataset.family === state.family && output.dataset.mounted === String(!!tab)) return;
  // A tab is mounted once and kept: one left during a two-minute video is
  // found as it was, its work still showing, when it is opened again.
  const was = output.dataset.family;
  if (was && output.dataset.mounted === "true") {
    kept[was] = {
      output: [...output.childNodes], bar: [...bar.childNodes],
      settings: [...settings.children].filter((n) => n.id !== "model-card" && n !== history.card),
    };
  }
  output.dataset.family = state.family;
  output.dataset.mounted = String(!!tab);
  for (const n of [...settings.children]) if (n.id !== "model-card") n.remove();
  output.replaceChildren();
  bar.replaceChildren();
  if (tab && kept[state.family]) {
    const k = kept[state.family];
    output.append(...k.output); bar.append(...k.bar); settings.append(...k.settings);
  } else if (tab) {
    tab.mount({ output, bar, settings });
  } else {
    output.append(el("p", { class: "empty" }, "This family has no tab yet; its models are served by the API."));
  }
  history.family = state.family;
  history.filter = null;
  settings.append(history.card);
  renderHistory();
}
const kept = {};

// The history card: the outputs kept in this browser, filtered by family.
const history = { family: null, filter: null, card: null, list: null, chips: null };
history.list = el("div", { class: "records", role: "list" });
history.chips = el("div", { class: "chips" });
// Clear forgets what the chips show: one family, or all of it.
history.clear = el("button", { class: "quiet", onclick: async () => {
  const f = history.filter === "all" ? null : history.family;
  if (confirm(f ? `Forget the ${labelOf(f)} outputs kept in this browser?` : "Forget every output kept in this browser?")) await clearRecords(f);
} }, "Clear the history");
history.card = card("History", history.chips, history.list, history.clear);
onHistory(() => renderHistory());

const labelOf = (f) => (families.find(([g]) => g === f) || [f, f])[1];

function ago(t) {
  const s = (Date.now() - t) / 1000;
  return s < 60 ? "just now" : s < 3600 ? `${Math.round(s / 60)} min ago` : s < 86400 ? `${Math.round(s / 3600)} h ago` : new Date(t).toLocaleDateString();
}

const thumbs = [];
async function renderHistory() {
  const records = await listRecords();
  for (const u of thumbs.splice(0)) URL.revokeObjectURL(u);
  if (!historyAvailable()) {
    history.chips.replaceChildren();
    history.clear.hidden = true;
    history.list.replaceChildren(el("p", { class: "empty" }, "This browser keeps no history here (a private window, or storage refused): outputs are not kept."));
    return;
  }
  const present = [...new Set(records.map((r) => r.family))];
  const shown = history.filter === "all" ? null : history.family;
  history.chips.replaceChildren(
    el("button", { type: "button", class: "chip", "aria-pressed": String(!shown), onclick: () => { history.filter = "all"; renderHistory(); } }, "All"),
    ...families.filter(([f]) => present.includes(f) || f === history.family).map(([f, l]) =>
      el("button", { type: "button", class: "chip", "aria-pressed": String(shown === f), onclick: () => { history.filter = null; history.family = f; renderHistory(); } }, l)));
  const mine = records.filter((r) => !shown || r.family === shown);
  history.clear.textContent = shown ? `Clear ${labelOf(shown)}` : "Clear all";
  history.clear.hidden = !mine.length;
  if (!mine.length) {
    history.list.replaceChildren(el("p", { class: "empty" }, records.length ? "Nothing of this family yet." : "What you make is kept here, in this browser."));
    return;
  }
  history.shown = mine;
  history.list.replaceChildren(...mine.map((rec, i) => tile(rec, i)));
  if (viewer.dialog && viewer.dialog.open) viewer.refresh();
}

function thumb(rec) {
  const o = rec.output;
  if (o.blob && (o.type === "image" || o.type === "video")) {
    const u = URL.createObjectURL(o.blob);
    thumbs.push(u);
    return o.type === "image" ? el("img", { src: u, alt: "" }) : el("video", { src: `${u}#t=0.1`, muted: true, playsinline: true, preload: "metadata" });
  }
  return icon({ audio: "audio", chat: "chat", json: "json" }[o.type] || "text", "glyph");
}

// actionsOf are what can be done with a record, as buttons.
function actionsOf(rec, after = () => {}) {
  const o = rec.output;
  const acts = [];
  if (o.blob) acts.push(el("button", { class: "quiet", onclick: () => downloadBlob(o.blob, o.name) }, "Download"));
  else if (o.text !== undefined) acts.push(el("button", { class: "quiet", onclick: () => downloadBlob(new Blob([o.text], { type: o.type === "json" ? "application/json" : "text/plain" }), o.name) }, "Download"));
  if (state.tabs[rec.family] && state.tabs[rec.family].fill) acts.push(el("button", { class: "quiet", onclick: () => { after(); replay(rec); } }, "Replay"));
  if (o.blob) {
    for (const [f, tab] of Object.entries(state.tabs)) {
      if (tab.takes && tab.takes.includes(o.type) && f !== rec.family) {
        acts.push(el("button", { class: "quiet", onclick: () => { after(); useIn(f, o.type, o.blob); } }, `Use in ${labelOf(f)}`));
      }
    }
  }
  return acts;
}

const figuresOf = (rec) => (rec.figures || []).filter(([, t]) => t).map(([l, t]) => (l ? `${l} ${t}` : t)).join(" · ");

// tile is a record in the history's grid: its picture, or its kind.
function tile(rec, i) {
  const visual = rec.output.blob && (rec.output.type === "image" || rec.output.type === "video");
  return el("button", { type: "button", class: `tile${visual ? "" : " plain"}`, role: "listitem",
    "aria-label": `${labelOf(rec.family)} by ${nameOf(rec.model)}, ${ago(rec.time)}`, onclick: () => openViewer(i) },
    thumb(rec),
    rec.output.type === "video" ? el("span", { class: "badge" }, "video") : null,
    visual ? null : el("span", { class: "tile-label" }, el("strong", {}, labelOf(rec.family)), el("small", {}, figuresOf(rec).split(" · ")[0] || ago(rec.time))));
}

// The viewer: one record large, the others a swipe or an arrow away.
const viewer = { dialog: null, at: 0, url: null, infos: false };

function openViewer(i) {
  if (!viewer.dialog) buildViewer();
  viewer.at = i;
  viewer.refresh();
  if (!viewer.dialog.open) viewer.dialog.showModal();
}

function buildViewer() {
  const d = el("dialog", { class: "viewer", "aria-label": "History" });
  const count = el("span", { class: "count" });
  const title = el("div", { class: "v-title" });
  const stage = el("div", { class: "v-stage" });
  const infos = el("div", { class: "v-infos", hidden: true });
  const acts = el("div", { class: "v-acts" });
  const close = () => d.close();
  const step = (k) => { const n = history.shown.length; if (n) { viewer.at = (viewer.at + k + n) % n; viewer.refresh(); } };
  const prev = el("button", { class: "quiet nav", "aria-label": "Previous", onclick: () => step(-1) }, icon("chevron", "icon left"));
  const next = el("button", { class: "quiet nav", "aria-label": "Next", onclick: () => step(1) }, icon("chevron", "icon right"));
  const info = el("button", { class: "quiet", onclick: () => { viewer.infos = !viewer.infos; infos.hidden = !viewer.infos; info.setAttribute("aria-pressed", String(viewer.infos)); } }, "Infos");
  const del = el("button", { class: "quiet danger", "aria-label": "Delete", onclick: async () => {
    const rec = history.shown[viewer.at];
    if (!rec || !confirm("Delete this output from the history?")) return;
    await deleteRecord(rec.id); // renderHistory follows, then refresh
  } }, icon("trash"), el("span", {}, "Delete"));
  d.append(
    el("div", { class: "v-top" }, el("button", { class: "quiet close", "aria-label": "Close", onclick: close }, icon("close")), count, title, del),
    stage, infos,
    el("div", { class: "v-bottom" }, prev, next, info, acts));
  d.addEventListener("close", () => { if (viewer.url) URL.revokeObjectURL(viewer.url); viewer.url = null; stage.replaceChildren(); });
  d.addEventListener("keydown", (ev) => { if (ev.key === "ArrowLeft") step(-1); if (ev.key === "ArrowRight") step(1); });
  let x0 = null;
  stage.addEventListener("touchstart", (ev) => { x0 = ev.touches[0].clientX; }, { passive: true });
  stage.addEventListener("touchend", (ev) => {
    if (x0 === null) return;
    const dx = ev.changedTouches[0].clientX - x0;
    x0 = null;
    if (Math.abs(dx) > 50) step(dx < 0 ? 1 : -1);
  });
  document.body.append(d);
  viewer.dialog = d;
  viewer.refresh = () => {
    const list = history.shown || [];
    if (!list.length) { close(); return; }
    viewer.at = Math.min(viewer.at, list.length - 1);
    const rec = list[viewer.at];
    count.textContent = `${viewer.at + 1} / ${list.length}`;
    title.replaceChildren(el("strong", {}, nameOf(rec.model)), el("small", {}, ` ${labelOf(rec.family)}, ${ago(rec.time)}`));
    if (viewer.url) URL.revokeObjectURL(viewer.url);
    viewer.url = rec.output.blob ? URL.createObjectURL(rec.output.blob) : null;
    stage.replaceChildren(stageOf(rec, viewer.url));
    const params = Object.entries(rec.params || {}).filter(([, v]) => v !== undefined && v !== "" && v !== null && typeof v !== "object");
    infos.replaceChildren(
      figuresOf(rec) ? el("p", { class: "v-figs" }, figuresOf(rec)) : null,
      params.length ? el("dl", {}, params.map(([k, v]) => [el("dt", {}, k), el("dd", {}, String(v))])) : null);
    acts.replaceChildren(...actionsOf(rec, close));
    prev.disabled = next.disabled = list.length < 2;
  };
}

// stageOf is a record shown large.
function stageOf(rec, url) {
  const o = rec.output;
  if (o.type === "image" && url) return el("img", { src: url, alt: rec.params && rec.params.prompt || "A picture" });
  if (o.type === "video" && url) return el("video", { src: url, controls: true, autoplay: true, loop: true, muted: true, playsinline: true });
  if (o.type === "audio" && url) return el("div", { class: "v-audio" }, icon("audio", "glyph big"), el("audio", { src: url, controls: true }));
  if (o.type === "chat") {
    return el("div", { class: "v-chat" }, ((rec.params && rec.params.messages) || []).map((m) =>
      el("div", { class: `msg ${m.role}` }, m.image ? el("img", { src: m.image, alt: "The picture sent" }) : null, el("p", {}, m.text))));
  }
  let text = o.text || "";
  if (o.type === "json") { try { text = JSON.stringify(JSON.parse(text), null, 2); } catch {} }
  if (text.length > 20000) text = text.slice(0, 20000) + "\n…";
  return el("pre", { class: `v-text${o.type === "json" ? " code" : ""}` }, text);
}

// switchTo opens a family's tab, mounted, and gives it back.
function switchTo(family, model) {
  state.family = family;
  location.hash = family;
  if (model && state.entries.some((e) => e.id === model && e.status.present)) {
    state.chosen[family] = model;
    localStorage.setItem("golem.chosen", JSON.stringify(state.chosen));
  }
  render();
  return state.tabs[family];
}

function replay(rec) {
  const tab = switchTo(rec.family, rec.model);
  if (tab && tab.fill) tab.fill(rec.params || {}, rec.inputs || {}, rec);
}

function useIn(family, type, blob) {
  const tab = switchTo(family);
  if (tab && tab.take) tab.take(type, blob);
}

// card is a card of the settings column; folded starts closed.
export function card(title, ...kids) {
  return el("details", { class: "card", open: true }, el("summary", {}, el("span", { class: "card-title" }, title), icon("chevron", "icon fold")), el("div", { class: "card-body" }, ...kids));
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

// dropZone holds one input file, an image or a sound: chosen, dropped, or
// set from the history. It shows what it holds.
export function dropZone({ kind, label, hint }) {
  let blob = null, url = null;
  const input = el("input", { type: "file", accept: kind === "image" ? "image/*" : "audio/*", hidden: true });
  const view = el("div", { class: "drop-view" });
  const zone = el("div", { class: "drop", tabindex: 0, role: "button", "aria-label": label },
    view, input);
  const show = () => {
    if (url) URL.revokeObjectURL(url);
    url = blob ? URL.createObjectURL(blob) : null;
    view.replaceChildren(!blob ? el("div", { class: "drop-empty" }, el("strong", {}, label), el("span", {}, hint || "Choose a file, drop one here, or use one from the history."))
      : kind === "image" ? el("img", { src: url, alt: label }) : el("audio", { controls: true, src: url }));
    zone.classList.toggle("full", !!blob);
  };
  const api = { el: zone, get: () => blob, set: (b) => { blob = b; show(); if (api.onchange) api.onchange(b); }, onchange: null };
  zone.addEventListener("click", (ev) => { if (ev.target.tagName !== "AUDIO") input.click(); });
  zone.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); input.click(); } });
  input.addEventListener("change", () => { if (input.files[0]) api.set(input.files[0]); input.value = ""; });
  zone.addEventListener("dragover", (ev) => { ev.preventDefault(); zone.classList.add("over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", (ev) => { ev.preventDefault(); zone.classList.remove("over"); if (ev.dataTransfer.files[0]) api.set(ev.dataTransfer.files[0]); });
  show();
  return api;
}

// The LoRAs on disk, asked once a page.
let loraList = null;
function loras() {
  loraList ||= api("/studio/api/loras").then((r) => r.json()).then((j) => j.loras.map((l) => l.name)).catch(() => []);
  return loraList;
}

// loraCard stacks up to max LoRAs, each a file of models/loras and a
// strength. pairs: Wan's, whose high and low files are one LoRA, named by
// its high file (the server finds the twin), lightx2v's left out (always
// applied).
export function loraCard({ max = 4, maxStrength = 2, pairs = false } = {}) {
  const rows = el("div", { class: "loras" });
  const add = el("button", { type: "button", class: "quiet" }, "Add a LoRA");
  const note = el("p", { class: "empty" });
  let names = [];
  const row = (pick = "", strength = 1) => {
    const sel = el("select", { "aria-label": "LoRA" }, names.map((n) => el("option", { value: n }, n.replace(/\.safetensors$/, ""))));
    if (pick) {
      if (!names.includes(pick)) sel.append(el("option", { value: pick }, `${pick} (not on disk)`));
      sel.value = pick;
    }
    const str = el("input", { type: "number", min: 0, max: maxStrength, step: 0.05, value: strength, "aria-label": "Strength" });
    const r = el("div", { class: "lora" }, sel, str, el("button", { type: "button", class: "quiet", title: "Remove", "aria-label": "Remove this LoRA", onclick: () => { r.remove(); sync(); } }, icon("close")));
    rows.append(r);
    sync();
  };
  const sync = () => { add.disabled = !names.length || rows.children.length >= max; };
  add.addEventListener("click", () => row());
  loras().then((all) => {
    names = pairs
      ? all.filter((n) => !/lightx2v/i.test(n) && !(/low/i.test(n) && all.includes(n.replace(/low/g, "high").replace(/LOW/g, "HIGH").replace(/Low/g, "High"))))
      : all;
    note.textContent = names.length ? `Up to ${max}, from the root's models/loras${pairs ? "; a LoRA's high and low files go together" : ""}.` : "No LoRA in the root's models/loras.";
    sync();
  });
  sync();
  return {
    el: card("LoRAs", note, rows, add),
    get: () => [...rows.children].map((r) => ({ name: r.querySelector("select").value, strength: +r.querySelector("input").value })).filter((l) => l.name && l.strength),
    set: async (list) => { await loras(); rows.replaceChildren(); for (const l of list || []) row(l.name, l.strength); sync(); },
  };
}

// base64Of is a blob's bytes in base64, as the routes take pictures and
// voices.
export async function base64Of(blob) {
  const url = await new Promise((ok, fail) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = () => fail(r.error); r.readAsDataURL(blob); });
  return url.slice(url.indexOf(",") + 1);
}

// b64Blob is base64 back to a blob of type.
export function b64Blob(b64, type) {
  return new Blob([Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))], { type });
}

// secs writes milliseconds as seconds.
export const secs = (ms) => ms >= 10000 ? `${(ms / 1000).toFixed(1)} s` : `${(ms / 1000).toFixed(2)} s`;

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
      card.replaceChildren("Loading ", el("strong", {}, childName(c)), "…");
      break;
    case "ready":
      seam.classList.add("on");
      card.replaceChildren(el("strong", {}, childName(c)), ` ${c.members && c.members.length > 1 ? "hold" : "holds"} the card, loaded in ${c.load_seconds.toFixed(1)} s.`);
      break;
    case "stopping":
      seam.classList.add("loading");
      card.replaceChildren("Putting ", el("strong", {}, childName(c)), " away…");
      break;
    case "failed":
      seam.classList.add("failed");
      card.replaceChildren(el("strong", {}, childName(c)), " did not start.");
      break;
    default:
      card.textContent = "The card is free.";
  }
  // On a phone the line is cut after three lines; the whole of it is here.
  card.title = card.textContent;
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

$("families").addEventListener("scroll", edges, { passive: true });
addEventListener("resize", edges);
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
