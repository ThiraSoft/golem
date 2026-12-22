// The Voice tab: both directions of speech at once. What is said is written
// down while it is being said, and a voice reads it back, the speaker's own
// when the speech model clones. The two models are loaded together.

import { addRecord } from "./history.js";
import { registerTab, entriesOf, onEvent, downloadBlob, el, card, field } from "./studio.js";
import { RATE, wavBlob, clipFrom, Player } from "./audio.js";
import { Ears } from "./ears.js";

const MINE = "\u0000mine";
const prefs = JSON.parse(localStorage.getItem("golem.voice") || "{}");
const save = () => localStorage.setItem("golem.voice", JSON.stringify(prefs));

// Trace draws the last seconds of sound, the speaker's in one colour and the
// machine's in the other.
class Trace {
  constructor(canvas) { this.canvas = canvas; this.bars = []; this.source = null; this.frame = 0; }
  // follow draws what level() says, in color, until follow(null).
  follow(level, color) {
    this.source = level ? { level, color } : null;
    if (level && !this.frame) this.frame = requestAnimationFrame((t) => this.draw(t));
  }
  draw(t) {
    const { canvas, bars } = this;
    const step = 5 * devicePixelRatio;
    const w = canvas.clientWidth * devicePixelRatio, h = canvas.clientHeight * devicePixelRatio;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    if (this.source && !(t - this.last < 40)) {
      this.last = t;
      bars.push({ v: Math.sqrt(Math.min(1, this.source.level())), color: this.source.color });
      while (bars.length > w / step) bars.shift();
    }
    const g = canvas.getContext("2d");
    g.clearRect(0, 0, w, h);
    bars.forEach((b, i) => {
      const tall = Math.max(2 * devicePixelRatio, b.v * h);
      g.fillStyle = b.color;
      g.fillRect(w - (bars.length - i) * step, (h - tall) / 2, step * 0.6, tall);
    });
    this.frame = this.source ? requestAnimationFrame((n) => this.draw(n)) : 0;
  }
}

function mount({ output, bar, settings }) {
  const colours = getComputedStyle(document.documentElement);
  const YOU = colours.getPropertyValue("--seam").trim(), IT = colours.getPropertyValue("--mist").trim();

  const canvas = el("canvas", { class: "voice-trace", "aria-hidden": "true" });
  const words = el("p", { class: "voice-words" }, "Press Listen and speak: the words appear as you say them, then a voice reads them back.");
  const status = el("p", { class: "voice-status", role: "status" });
  const figures = el("div", { class: "voice-figures" });
  const after = el("div", { class: "row" });
  output.append(el("div", { class: "voice" }, canvas, words, status, figures, after));
  const trace = new Trace(canvas);

  const text = el("textarea", { rows: 1, placeholder: "Or write something to say", "aria-label": "Something to say" });
  const listen = el("button", { class: "act" }, "Listen");
  const speak = el("button", { class: "quiet" }, "Speak");
  const stop = el("button", { class: "quiet", hidden: true }, "Stop");
  bar.append(text, speak, listen, stop);

  const earsSel = el("select", { id: "vo-ears" });
  const speechSel = el("select", { id: "vo-speech" });
  const voiceSel = el("select", { id: "vo-voice" });
  const langSel = el("select", { id: "vo-lang" });
  const langRow = field("Language", langSel);
  const back = el("input", { id: "vo-back", type: "checkbox", checked: prefs.back !== false });
  const mineNote = el("p", { class: "empty" });
  settings.append(
    card("Listening", field("Written down by", earsSel)),
    card("Speaking", field("Read by", speechSel), el("div", { class: "fields" }, field("Voice", voiceSel), langRow), mineNote,
      el("label", { class: "voice-check", for: "vo-back" }, back, "Read back what I say")));

  let mine = null;   // { seconds, dataURL, text }: the last thing said
  let phase = "";    // "", "opening", "listening", "writing", "speaking"
  let player = null, abort = null;

  const speech = () => entriesOf("speech").find((e) => e.id === speechSel.value);
  // Both models in one child, so that neither puts the other away.
  const group = () => [earsSel.value, speechSel.value].filter(Boolean).join("+");
  const say = (msg, bad = false) => { status.textContent = msg; status.classList.toggle("error", bad); };
  const figure = (value, what) => figures.append(el("p", { class: "figure" }, value, el("small", {}, what)));

  function enter(p) {
    phase = p;
    listen.hidden = !["", "listening"].includes(p);
    listen.textContent = p === "listening" ? "Done" : "Listen";
    listen.disabled = !earsSel.value;
    speak.hidden = p !== "";
    speak.disabled = !speechSel.value;
    stop.hidden = p !== "speaking" && p !== "opening";
    for (const s of [earsSel, speechSel]) s.disabled = p !== "";
  }

  const pick = (sel, entries, want) => {
    sel.replaceChildren(...entries.map((e) => el("option", { value: e.id }, e.name)));
    sel.value = entries.some((e) => e.id === want) ? want : (entries[0] || { id: "" }).id;
  };
  function fill() {
    if (phase) return;
    pick(earsSel, entriesOf("listen"), prefs.ears || "voxtral-realtime");
    pick(speechSel, entriesOf("speech"), prefs.speech);
    fillVoices();
    enter("");
    const missing = [!earsSel.value && "Transcribe", !speechSel.value && "Speech"].filter(Boolean);
    if (missing.length) say(`Download a model in ${missing.join(" and in ")} first.`, true);
    else if (status.classList.contains("error")) say("");
  }
  function fillVoices() {
    const e = speech();
    const opts = ((e && e.voices) || []).map((v) => el("option", { value: v }, v));
    if (e && e.clone) opts.push(el("option", { value: MINE }, "Yours"));
    voiceSel.replaceChildren(...opts);
    const has = (v) => [...voiceSel.options].some((o) => o.value === v);
    voiceSel.value = has(prefs.voice) ? prefs.voice : has(e && e.default_voice) ? e.default_voice : (opts[0] || { value: "" }).value;
    const langs = (e && e.languages) || [];
    langSel.replaceChildren(...langs.map((l) => el("option", { value: l }, l)));
    const wanted = [prefs.lang, "french"].find((l) => langs.includes(l));
    if (wanted) langSel.value = wanted;
    langRow.hidden = langs.length < 2;
    note();
  }
  function note() {
    const e = speech();
    mineNote.hidden = voiceSel.value !== MINE;
    if (mineNote.hidden) return;
    const [lo, hi] = e.clip_seconds || [5, 30];
    mineNote.textContent = `Copied from the last thing you said, ${lo} to ${hi} seconds of it, and forgotten when the page closes.` +
      (mine ? ` It lasted ${mine.seconds.toFixed(1)} s.` : "");
  }
  earsSel.addEventListener("change", () => { prefs.ears = earsSel.value; save(); });
  speechSel.addEventListener("change", () => { prefs.speech = speechSel.value; save(); fillVoices(); });
  voiceSel.addEventListener("change", () => { prefs.voice = voiceSel.value; save(); note(); });
  langSel.addEventListener("change", () => { prefs.lang = langSel.value; save(); });
  back.addEventListener("change", () => { prefs.back = back.checked; save(); });

  let peak = 0;
  const ears = new Ears({
    heard: (t) => { words.textContent = t.trim(); words.classList.add("live"); },
    level: (p) => { peak = Math.max(peak, p); },
  });
  const micLevel = () => { const p = peak; peak = 0; return p; };

  function fail(err) {
    ears.cancel();
    ears.release();
    trace.follow(null);
    say(err.message, true);
    words.classList.remove("live");
    enter("");
  }

  let turn = 0; // a turn given up while its model loads must not start after
  async function begin() {
    const mineTurn = ++turn;
    figures.replaceChildren();
    after.replaceChildren();
    words.textContent = "";
    enter("opening");
    say("Speak: what you say while the model loads is kept.");
    trace.follow(micLevel, YOU);
    try {
      await ears.start(group());
    } catch (err) {
      if (turn !== mineTurn) return;
      fail(err.name === "NotAllowedError" || !navigator.mediaDevices
        ? new Error("No microphone: allow it, and open the page on localhost or over HTTPS.") : err);
      return;
    }
    if (turn !== mineTurn) { ears.cancel(); ears.release(); return; }
    say("Listening.");
    enter("listening");
  }

  async function done() {
    const mineTurn = ++turn;
    enter("writing");
    say("Finishing the last words.");
    trace.follow(null);
    const from = performance.now();
    let heard;
    try { heard = await ears.stop(); } catch (err) { fail(err); return; }
    if (turn !== mineTurn) return;
    const waited = (performance.now() - from) / 1000;
    const sound = ears.sound();
    ears.release();
    words.classList.remove("live");
    words.textContent = heard.text || "Nothing was heard.";
    say("");
    if (!heard.text) { enter(""); return; }
    figure(`${waited.toFixed(2)} s`, `from the end of ${sound.seconds.toFixed(1)} s of speech to its last word`);
    mine = { seconds: sound.seconds, wav: sound.wav, text: heard.text };
    note();
    if (back.checked && speechSel.value) await read(heard.text);
    else {
      addRecord({ family: "voice", model: earsSel.value, params: { input: heard.text },
        figures: [["last word after", `${waited.toFixed(2)} s`]],
        output: { type: "text", name: `golem-voice-${Date.now()}.txt`, text: heard.text + "\n" } });
      enter("");
    }
  }

  // clip is the speaker's voice as the speech model wants it.
  async function clip(e) {
    const [lo, hi] = e.clip_seconds || [5, 30];
    if (!mine || mine.seconds < lo) throw new Error(`Your voice needs ${lo} seconds of speech: say a longer sentence first.`);
    if (mine.seconds > hi) throw new Error(`Your voice is copied from ${hi} seconds of speech at most: say something shorter first.`);
    mine.dataURL ||= (await clipFrom(mine.wav)).dataURL;
    return mine.dataURL;
  }

  async function read(input) {
    const e = speech();
    if (!e) return;
    enter("speaking");
    say(`Waiting for ${e.name}.`);
    const own = voiceSel.value === MINE;
    const body = { model: group(), input, voice: voiceSel.value, response_format: "pcm", stream: true };
    if (!langRow.hidden) body.lang_code = langSel.value;
    abort = new AbortController();
    const mineAbort = abort;
    const p = player = new Player();
    const chunks = [];
    let bytes = 0, first = 0;
    try {
      if (own) {
        body.voice = await clip(e);
        if (e.needs_voice_text) body.voice_text = mine.text;
      }
      const start = performance.now();
      const resp = await fetch("/v1/audio/speech", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: abort.signal });
      if (!resp.ok) {
        let msg = `${resp.status} ${resp.statusText}`;
        try { msg = (await resp.json()).error.message || msg; } catch {}
        throw new Error(msg);
      }
      const reader = resp.body.getReader();
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        if (!first) { first = performance.now(); say("Speaking."); trace.follow(() => p.level(), IT); }
        chunks.push(value);
        bytes += value.length;
        p.push(value);
      }
      if (!first) throw new Error("The voice said nothing.");
      const audio = bytes / 2 / RATE, wall = Math.max((performance.now() - first) / 1000, 0.001);
      const sound = `${((first - start) / 1000).toFixed(2)} s`, rate = `${(audio / wall).toFixed(1)}× real time`;
      figure(sound, "from the text to the first sound");
      figure(rate, `${audio.toFixed(1)} s of speech made in ${wall.toFixed(1)} s`);
      const wav = wavBlob(chunks), name = `golem-voice-${Date.now()}.wav`;
      after.replaceChildren(el("button", { class: "quiet", onclick: () => downloadBlob(wav, name) }, "Download WAV"));
      addRecord({ family: "voice", model: e.id, params: { input, voice: own ? "yours" : voiceSel.value },
        figures: [["", rate], ["first sound", sound]], output: { type: "audio", name, blob: wav } });
      // Made faster than it is said: Stop stays until it has all played.
      await new Promise((ok) => {
        const t = setTimeout(ok, p.remaining() * 1000 + 300);
        mineAbort.signal.addEventListener("abort", () => { clearTimeout(t); ok(); });
      });
      say("");
    } catch (err) {
      if (err.name === "AbortError") say("Stopped."); else say(err.message, true);
    }
    trace.follow(null);
    p.close();
    enter("");
  }

  listen.addEventListener("click", () => (phase === "listening" ? done() : begin()));
  speak.addEventListener("click", () => {
    const input = text.value.trim();
    if (!input || phase) return;
    figures.replaceChildren();
    after.replaceChildren();
    words.textContent = input;
    read(input);
  });
  text.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); speak.click(); }
  });
  stop.addEventListener("click", () => {
    if (phase === "opening") {
      turn++;
      ears.cancel();
      ears.release();
      trace.follow(null);
      say("Stopped.");
      enter("");
    } else if (abort) {
      abort.abort();
      player.close();
    }
  });

  onEvent("catalog", () => setTimeout(fill, 500)); // once the shell has listed it again
  fill();
  filler = (params) => { if (!phase) { text.value = params.input || ""; words.textContent = text.value; } };
}

let filler = () => {};

registerTab({ id: "voice", family: "voice", picksModels: true, mount, fill: (p) => filler(p) });
