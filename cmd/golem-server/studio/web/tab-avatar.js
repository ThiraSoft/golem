// The Avatar tab: a character animated live on the card, who says what she
// is given in a voice, with an emotion on her face for each sentence. The
// page is the only orchestrator: it chains golem's public routes, the voice
// (/v1/audio/speech), the emotions (/v1/embeddings) and the face
// (/v1/face/live), all in one group the studio loads together.

import { registerTab, entriesOf, chosenModel, childState, api, sse, el, card, field, dropZone, onEvent } from "./studio.js";
import { RATE, toFloat, toInt16, wavBlob, pieces as cutRuns } from "./audio.js";
import { Sentences, stripTags, centroids, nearestEmotion, EMBED_PREFIX, Scheduler, checkPicture, parseFrame, PICTURE_RULE } from "./avatar.js";

// NYX is the demo's voice, a clip the clone model speaks with.
const NYX = "\u0000nyx";
const NONE = "";
// URL is the agent choice that is no golem model but an address.
const URL_AGENT = "\u0000url";
// The agent's default, and the models that hear sound themselves, the one
// to switch to first.
const DEFAULT_AGENT = "gemma4-12b";
const HEARS = ["gemma4-12b", "gemma4-e2b"];
const SYSTEM = "You are Morgane, the demo character of golem, an open-source engine that runs everything you are made of " +
  "on one graphics card: the ears that hear the person in front of the screen, the model that thinks your answers, " +
  "the voice you speak with and the face they are watching, drawn thirty times a second. You know it, and you are " +
  "sarcastic about it, and about most things: dry, deadpan, never mean, teasing about being a demo, about sharing the " +
  "card, or about your face being computed while you talk, but you still answer what you are asked. " +
  "Answer as you would speak: short, natural sentences, no lists, no markdown unless asked for code.";

// Ears hears the microphone while the button is held: the samples at 24 kHz,
// kept for the model that hears them itself and sent as they come to the
// live transcription, whose words it returns when the button is let go.
class Ears {
  constructor() { this.stream = null; this.ctx = null; this.runs = []; this.on = false; this.session = null; }

  async start(transcribeModel) {
    this.runs = [];
    if (!this.stream) {
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
      this.ctx = new AudioContext({ sampleRate: RATE });
      await this.ctx.audioWorklet.addModule("/static/pcm-worklet.js");
      const tap = new AudioWorkletNode(this.ctx, "pcm-tap");
      tap.port.onmessage = (e) => { if (this.on) { this.runs.push(e.data); if (this.session) this.session.pending.push(e.data); } };
      this.ctx.createMediaStreamSource(this.stream).connect(tap);
    }
    if (this.ctx.state === "suspended") await this.ctx.resume();
    this.on = true;
    if (transcribeModel) await this.open(transcribeModel);
  }

  // open starts a live transcription through the studio's bridge.
  async open(model) {
    const s = { pending: [...this.runs], chain: Promise.resolve(), text: "", final: null };
    this.session = s;
    const opened = await (await api(`/studio/api/listen?model=${encodeURIComponent(model)}`, { body: {} })).json();
    s.id = opened.id;
    s.done = new Promise((ok, fail) => {
      s.es = new EventSource(`/studio/api/listen/${s.id}/events`);
      s.es.onmessage = (m) => {
        const d = JSON.parse(m.data);
        if (d.text !== undefined) s.text += d.text;
        else if (d.final !== undefined) { s.es.close(); ok(d.final); }
        else if (d.error !== undefined) { s.es.close(); fail(new Error(d.error)); }
      };
      s.es.onerror = () => { if (s.es.readyState === EventSource.CLOSED) fail(new Error("The transcription stopped.")); };
    });
    s.timer = setInterval(() => this.flush(s), 200);
  }

  flush(s) {
    const runs = s.pending; s.pending = [];
    for (const piece of cutRuns(runs, RATE)) {
      const pcm = toInt16(piece);
      s.chain = s.chain.then(() => fetch(`/studio/api/listen/${s.id}/audio`, { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: pcm }));
    }
    return s.chain;
  }

  // stop lets go of the button: the words heard, or the sound itself when
  // nothing transcribes.
  async stop() {
    this.on = false;
    const s = this.session;
    this.session = null;
    if (!s) return { wav: wavBlob(this.runs.map((r) => toInt16(r))), seconds: this.runs.reduce((a, r) => a + r.length, 0) / RATE };
    clearInterval(s.timer);
    await this.flush(s);
    await fetch(`/studio/api/listen/${s.id}/end`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    return { text: (await s.done).trim() };
  }

  cancel() {
    this.on = false;
    const s = this.session;
    this.session = null;
    if (s) { clearInterval(s.timer); if (s.es) s.es.close(); if (s.id) fetch(`/studio/api/listen/${s.id}/end`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }); }
  }
}
const prefs = JSON.parse(localStorage.getItem("golem.avatar") || "{}");
const save = () => localStorage.setItem("golem.avatar", JSON.stringify(prefs));

// Voice plays 16-bit PCM pieces back to back, and can stop at once.
class Voice {
  constructor() { this.ctx = null; this.at = 0; this.sources = new Set(); }
  open() {
    if (!this.ctx || this.ctx.state === "closed") this.ctx = new AudioContext();
    if (this.ctx.state === "suspended") this.ctx.resume();
    return this.ctx;
  }
  // now is the time the speakers play, on the clock pieces are scheduled on.
  now() { return this.ctx ? this.ctx.currentTime - (this.ctx.outputLatency || this.ctx.baseLatency || 0) : 0; }
  // push schedules bytes (an even count) and says when they play.
  push(bytes) {
    const ctx = this.open();
    const f = toFloat(bytes);
    const buf = ctx.createBuffer(1, f.length, RATE);
    buf.copyToChannel(f, 0);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    // A little room past now, or the first piece starts cut.
    this.at = Math.max(this.at, ctx.currentTime + 0.12);
    const start = this.at;
    src.start(start);
    this.sources.add(src);
    src.onended = () => this.sources.delete(src);
    this.at += buf.duration;
    return { start, end: this.at };
  }
  stop() {
    for (const s of this.sources) { try { s.stop(); } catch {} }
    this.sources.clear();
    this.at = 0;
  }
}

// Even keeps a stream's bytes in pairs: a sample cut between two pieces is
// held for the next.
class Even {
  constructor() { this.carry = null; }
  take(bytes) {
    if (this.carry) { const b = new Uint8Array(this.carry.length + bytes.length); b.set(this.carry); b.set(bytes, this.carry.length); bytes = b; this.carry = null; }
    if (bytes.length & 1) { this.carry = bytes.slice(-1); bytes = bytes.slice(0, -1); }
    return bytes;
  }
}

// Face is the socket to the face, and the canvas it draws on.
class Face {
  constructor(canvas, scheduler, voice, onClose) {
    this.canvas = canvas; this.g = canvas.getContext("2d");
    this.sched = scheduler; this.voice = voice; this.onClose = onClose;
    this.ws = null; this.group = ""; this.waiting = null;
    this.decoding = Promise.resolve();
    this.drawn = null; this.open_ = null; this.shut = null; this.blinkUntil = 0; this.nextBlink = 0;
    this.lineOf = null; // (line) => its emotion label, for the chip
    this.still = null; // what shows before the face ever answered: the picture, unmoving
    requestAnimationFrame((t) => this.tick(t));
  }

  live() { return this.ws && this.ws.readyState === WebSocket.OPEN; }

  // open connects to the face of group and sets picture; it resolves once
  // the face is ready.
  async open(group, picture, background) {
    this.close();
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/v1/face/live?model=${encodeURIComponent(group)}&background=${background}`);
    ws.binaryType = "arraybuffer";
    this.ws = ws; this.group = group;
    ws.onmessage = (m) => this.message(m);
    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.ws = null;
      if (this.waiting) { this.waiting.fail(new Error("The face closed before it was ready: the card may be busy with another model.")); this.waiting = null; }
      this.onClose();
    };
    await new Promise((ok, fail) => { ws.onopen = ok; ws.onerror = () => fail(new Error("The face did not open.")); });
    await this.picture(picture);
  }

  close() { if (this.ws) { const ws = this.ws; this.ws = null; ws.close(); } }

  // picture sends a picture and resolves when the face takes it, or throws
  // the server's refusal; the face keeps the one before.
  picture(p) {
    return new Promise((ok, fail) => {
      this.waiting = { ok, fail };
      this.send({ type: "picture", high: !!p.high });
      this.ws.send(p.png);
      if (p.high) this.ws.send(p.high);
    });
  }

  send(msg) { if (this.live()) this.ws.send(JSON.stringify(msg)); }
  sendBytes(b) { if (this.live()) this.ws.send(b); }

  message(m) {
    if (typeof m.data === "string") {
      const msg = JSON.parse(m.data);
      if (msg.type === "ready" && this.waiting) { this.waiting.ok(); this.waiting = null; }
      if (msg.type === "error") {
        if (this.waiting) { this.waiting.fail(new Error(msg.message)); this.waiting = null; }
        else console.warn("face:", msg.message);
      }
      return;
    }
    const f = parseFrame(m.data);
    // Decoded one after the other, so a line's frames stay in order.
    this.decoding = this.decoding.then(async () => {
      f.bitmap = await createImageBitmap(new Blob([f.jpeg], { type: "image/jpeg" }));
      delete f.jpeg;
      if (f.rest) { if (f.shut) this.shut = f; else this.open_ = f; }
      this.sched.frame(f);
    }).catch(() => {});
  }

  tick(t) {
    requestAnimationFrame((u) => this.tick(u));
    let f = this.sched.pick(this.voice.now());
    if (!this.live() && this.open_) {
      // The server is gone (the card went to another model): the last
      // face rests here, and blinks, until the next turn brings it back.
      if (t > this.nextBlink) { this.blinkUntil = t + 150; this.nextBlink = t + 2500 + Math.random() * 3500; }
      f = t < this.blinkUntil && this.shut ? this.shut : this.open_;
    }
    if (!f && this.still) f = this.still;
    if (!f || f === this.drawn || !f.bitmap) return;
    if (this.canvas.width !== f.bitmap.width) { this.canvas.width = f.bitmap.width; this.canvas.height = f.bitmap.height; }
    this.g.drawImage(f.bitmap, 0, 0);
    this.drawn = f;
    if (this.lineOf) this.lineOf(f.rest ? null : f.line);
  }
}

function mount({ output, bar, settings }) {
  const canvas = el("canvas", { class: "avatar-canvas", width: 448, height: 448, role: "img", "aria-label": "The character" });
  const mood = el("span", { class: "avatar-mood", hidden: true });
  const status = el("p", { class: "avatar-status", role: "status" });
  const credit = el("p", { class: "avatar-credit" }, "Morgane · Generated with Krea 2");
  const lines = el("div", { class: "avatar-lines", "aria-live": "polite" });
  output.append(el("div", { class: "avatar" },
    el("div", { class: "avatar-face" }, canvas, mood), credit, status, lines));

  const text = el("textarea", { id: "av-text", rows: 1, placeholder: "Something for her to say", "aria-label": "What she says", title: "Enter says it, Shift+Enter starts a new line" });
  const say = el("button", { class: "act" }, "Say");
  const stop = el("button", { class: "quiet", hidden: true }, "Stop");
  const talk = el("button", { class: "quiet avatar-talk", type: "button", title: "Hold to talk", "aria-label": "Hold to talk" }, "Talk");
  bar.append(text, talk, say, stop);

  // The engines.
  const speechSel = el("select", { id: "av-speech" });
  const voiceSel = el("select", { id: "av-voice" });
  const embedSel = el("select", { id: "av-embed" });
  // The agent and the ears.
  const agentSel = el("select", { id: "av-agent" });
  const urlIn = el("input", { id: "av-url", type: "url", placeholder: "the agent's /v1 address", value: prefs.url || "" });
  const urlModel = el("input", { id: "av-url-model", type: "text", placeholder: "its model, if it asks for one", value: prefs.urlModel || "" });
  const urlRow = el("div", { class: "fields" }, field("Address (OpenAI-compatible)", urlIn), field("Model", urlModel));
  const systemIn = el("textarea", { id: "av-system", rows: 3 }, prefs.system || SYSTEM);
  const agentNote = el("p", { class: "empty" });
  const fresh = el("button", { class: "quiet", type: "button" }, "New conversation");
  const earsSel = el("select", { id: "av-ears" });
  const earsNote = el("p", { class: "empty" });
  settings.append(card("Agent", field("Who answers", agentSel), urlRow, field("What she is told first", systemIn), agentNote, fresh),
    card("Ears", field("Hold to talk is", earsSel), earsNote));
  settings.append(card("Voice", el("div", { class: "fields" }, field("Speech model", speechSel), field("Voice", voiceSel))),
    card("Emotions", field("Read from each sentence by", embedSel),
      el("p", { class: "empty" }, "A tag such as [joy] at the start of a sentence sets its emotion; without one, the sentence's embedding is compared with each emotion's example sentences.")));

  // The picture.
  const drop = dropZone({ kind: "image", label: "Another character", hint: `A PNG of ${PICTURE_RULE}.` });
  const pictureNote = el("p", { class: "empty" });
  const back = el("button", { class: "quiet", hidden: true }, "Back to Morgane");
  settings.append(card("Picture", drop.el, pictureNote, back),
    card("Credits", el("p", { class: "empty" },
      "Morgane and her voice (nyx) are golem's author's, generated with Krea 2 and Pocket TTS. The face is ",
      // The address comes from the catalogue: the page names none itself.
      ((chosenModel("face") || {}).licence || {}).url
        ? el("a", { href: chosenModel("face").licence.url, target: "_blank", rel: "noreferrer" }, "Talking Head Anime 3")
        : "Talking Head Anime 3",
      ", by Pramook Khungurn, CC BY 4.0. Voice and ears by Kyutai, CC BY 4.0.")));

  const sched = new Scheduler();
  const voice = new Voice();
  let emotions = [];   // from the face: {name, label, anchors}
  let emotionInstructions = "";
  let cents = null;    // the emotions' centroids, for the embed model of cents.model
  let nyx = null;      // the demo voice as a data URL
  let morgane = null;  // {png, high}
  let picture = null;  // the one the face shows
  let turn = null;     // the turn speaking now
  let lineNo = 0;
  const labels = new Map(); // line → its emotion's label

  const faceLink = new Face(canvas, sched, voice, () => { setStatus("The card went to another model: the next turn brings her back."); });
  faceLink.lineOf = (n) => {
    const l = n === null ? null : labels.get(n);
    mood.hidden = !l; mood.textContent = l || "";
  };

  function setStatus(msg, bad = false) { status.textContent = msg; status.classList.toggle("error", bad); }

  // fillEngines lists what is on disk, keeping the choices made.
  function fillEngines() {
    const speech = entriesOf("speech");
    speechSel.replaceChildren(...speech.map((e) => el("option", { value: e.id }, e.name)));
    const want = prefs.speech || "pocket-tts-en-clone";
    speechSel.value = speech.some((e) => e.id === want) ? want : (speech.find((e) => e.clone) || speech[0] || {}).id || "";
    fillVoices();
    const embeds = entriesOf("embed");
    embedSel.replaceChildren(el("option", { value: NONE }, "Tags only"), ...embeds.map((e) => el("option", { value: e.id }, e.name)));
    embedSel.value = prefs.embed !== undefined && (prefs.embed === NONE || embeds.some((e) => e.id === prefs.embed)) ? prefs.embed : (embeds[0] || { id: NONE }).id;
    const chats = entriesOf("chat");
    agentSel.replaceChildren(el("option", { value: NONE }, "No one: she reads what you write"),
      ...chats.map((e) => el("option", { value: e.id }, e.name)), el("option", { value: URL_AGENT }, "An agent at an address"));
    const wantAgent = prefs.agent !== undefined ? prefs.agent : DEFAULT_AGENT;
    agentSel.value = [...agentSel.options].some((o) => o.value === wantAgent) ? wantAgent : (chats[0] ? chats[0].id : NONE);
    const ears = [el("option", { value: NONE }, "Off")];
    if (entriesOf("listen").length) ears.push(el("option", { value: "transcribed" }, `Transcribed (${entriesOf("listen")[0].name})`));
    if (chats.some((e) => HEARS.includes(e.id))) ears.push(el("option", { value: "native" }, "Heard by the model itself (Gemma 4)"));
    earsSel.replaceChildren(...ears);
    const wantEars = prefs.ears !== undefined ? prefs.ears : "transcribed";
    earsSel.value = [...earsSel.options].some((o) => o.value === wantEars) ? wantEars : NONE;
    showAgent();
    say.disabled = !chosenModel("face") || !speechSel.value;
    if (!chosenModel("face")) setStatus("Download the face model (Talking Head Anime 3) from the Model card first.", true);
    else if (!speechSel.value) setStatus("Download a speech model first: Pocket TTS English, to clone, gives her own voice.", true);
    else if (status.classList.contains("error")) setStatus("");
  }
  function fillVoices() {
    const e = entriesOf("speech").find((x) => x.id === speechSel.value);
    const opts = [];
    if (e && e.clone) opts.push(el("option", { value: NYX }, "nyx, Morgane's"));
    for (const v of (e && e.voices) || []) opts.push(el("option", { value: v }, v));
    voiceSel.replaceChildren(...opts);
    const want = prefs.voice || NYX;
    voiceSel.value = [...voiceSel.options].some((o) => o.value === want) ? want : (voiceSel.options[0] || {}).value || "";
  }
  function showAgent() {
    urlRow.hidden = agentSel.value !== URL_AGENT;
    systemIn.parentElement.hidden = fresh.hidden = !agentSel.value;
    talk.hidden = !agentSel.value || !earsSel.value;
    say.textContent = agentSel.value ? "Send" : "Say";
    text.placeholder = agentSel.value ? "Talk to her" : "Something for her to say";
    agentNote.textContent = agentSel.value === URL_AGENT
      ? "The page calls the address itself: the agent must allow this page's origin (CORS). Her emotions are read from her sentences."
      : agentSel.value ? "Told to tag each sentence with its emotion, which her face shows." : "";
    earsNote.textContent = earsSel.value === "native" ? "The agent hears the recording itself: only Gemma 4 does, and it takes the place of another agent chosen above until the ears change again."
      : earsSel.value === "transcribed" ? "What you say is written down as you speak, then sent." : "";
  }
  let beforeNative = null; // the agent chosen before the ears went native
  agentSel.addEventListener("change", () => {
    beforeNative = null;
    if (earsSel.value === "native" && !HEARS.includes(agentSel.value)) {
      earsSel.value = entriesOf("listen").length ? "transcribed" : NONE;
      prefs.ears = earsSel.value;
      setStatus("That agent does not hear sound: what you say is transcribed for it.");
    }
    prefs.agent = agentSel.value; save(); showAgent();
  });
  earsSel.addEventListener("change", () => {
    if (earsSel.value === "native") {
      if (!HEARS.includes(agentSel.value)) {
        beforeNative = agentSel.value;
        agentSel.value = HEARS.find((id) => entriesOf("chat").some((e) => e.id === id));
        setStatus(`${agentSel.selectedOptions[0].textContent} answers now, hearing you itself: her engines load again on the next turn.`);
      }
    } else if (beforeNative !== null) {
      agentSel.value = beforeNative;
      beforeNative = null;
      setStatus("The agent before is back: her engines load again on the next turn.");
    }
    prefs.ears = earsSel.value; prefs.agent = agentSel.value; save(); showAgent();
  });
  urlIn.addEventListener("change", () => { prefs.url = urlIn.value.trim(); save(); });
  urlModel.addEventListener("change", () => { prefs.urlModel = urlModel.value.trim(); save(); });
  systemIn.addEventListener("change", () => { prefs.system = systemIn.value; save(); });
  speechSel.addEventListener("change", () => { prefs.speech = speechSel.value; save(); fillVoices(); });
  voiceSel.addEventListener("change", () => { prefs.voice = voiceSel.value; save(); });
  embedSel.addEventListener("change", () => { prefs.embed = embedSel.value; cents = null; save(); });

  // group is the models the page needs together, as every request names them.
  const agentId = () => agentSel.value && agentSel.value !== URL_AGENT ? agentSel.value : "";
  const transcriber = () => earsSel.value === "transcribed" ? (entriesOf("listen")[0] || {}).id || "" : "";
  const group = () => [chosenModel("face"), { id: speechSel.value }, embedSel.value ? { id: embedSel.value } : null,
    { id: agentId() }, { id: transcriber() }]
    .filter((e) => e && e.id).map((e) => e.id).join("+");

  const background = () => {
    const c = getComputedStyle(canvas.parentElement).backgroundColor.match(/\d+/g) || [17, 21, 27];
    return c.slice(0, 3).map((x) => (+x).toString(16).padStart(2, "0")).join("");
  };

  async function fetchBytes(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: ${(await r.text()).trim() || r.status}`);
    return r.arrayBuffer();
  }

  // ready makes sure the group is in the card and the face open, loading
  // them if another client took the card since.
  let readying = null;
  function ready() {
    if (!readying) readying = prepare().finally(() => { readying = null; });
    return readying;
  }
  async function prepare() {
    const g = group();
    if (faceLink.live() && faceLink.group === g) return g;
    setStatus("Loading her engines…");
    await api("/studio/api/load", { body: { id: g } });
    if (!morgane) {
      const [png, high] = await Promise.all([fetchBytes("/studio/face/morgane.png"), fetchBytes("/studio/face/morgane_hd.png").catch(() => null)]);
      morgane = { png, high, name: "Morgane" };
    }
    if (!picture) { picture = morgane; still(picture); }
    const info = await (await api(`/v1/face/emotions?model=${encodeURIComponent(g)}`)).json();
    emotions = info.emotions;
    emotionInstructions = info.instructions;
    if (embedSel.value && (!cents || cents.model !== embedSel.value)) {
      const input = emotions.flatMap((e) => e.anchors.map((a) => EMBED_PREFIX + a));
      const resp = await (await api("/v1/embeddings", { body: { model: g, input } })).json();
      cents = { model: embedSel.value, list: centroids(emotions, resp.data.map((d) => d.embedding)) };
    }
    await faceLink.open(g, picture, background());
    setStatus("");
    return g;
  }

  // still draws the picture where the face will be, framed as the face
  // frames it, until the face answers.
  async function still(p) {
    try {
      const big = await createImageBitmap(new Blob([p.high || p.png], { type: "image/png" }));
      const k = big.width / 512;
      const c = new OffscreenCanvas(448, 448);
      const g2 = c.getContext("2d");
      g2.fillStyle = getComputedStyle(canvas.parentElement).backgroundColor;
      g2.fillRect(0, 0, 448, 448);
      // The face's view of the picture: (144, 32) to (368, 256).
      g2.drawImage(big, 144 * k, 32 * k, 224 * k, 224 * k, 0, 0, 448, 448);
      faceLink.still = { bitmap: c.transferToImageBitmap(), rest: true, seq: -1 };
      faceLink.drawn = null;
    } catch {}
  }

  async function emotionOf(text, g) {
    if (!cents) return null;
    const resp = await (await api("/v1/embeddings", { body: { model: g, input: [EMBED_PREFIX + text] } })).json();
    return nearestEmotion(resp.data[0].embedding, cents.list);
  }

  async function voiceParam() {
    if (voiceSel.value !== NYX) return voiceSel.value;
    if (!nyx) {
      const b = new Blob([await fetchBytes("/studio/face/nyx.wav")], { type: "audio/wav" });
      nyx = await new Promise((ok) => { const r = new FileReader(); r.onload = () => ok(r.result); r.readAsDataURL(b); });
    }
    return nyx;
  }

  function addLine(textShown, emotion, code) {
    const label = emotion ? (emotions.find((e) => e.name === emotion) || {}).label || emotion : "";
    const node = code ? el("pre", { class: "avatar-code" }, textShown)
      : el("p", { class: "avatar-line" }, label ? el("span", { class: "chip" }, label) : null, textShown);
    lines.append(node);
    node.scrollIntoView({ block: "nearest" });
    return label;
  }

  // sayPiece speaks one sentence: its emotion, its voice into the speakers
  // and the face at once.
  async function sayPiece(p, t, g) {
    if (p.code) { addLine(p.text, null, true); return; }
    const tagged = stripTags(p.text, emotions);
    if (!tagged.text) return;
    const emotion = tagged.emotion || await emotionOf(tagged.text, g);
    if (t.stopped) return;
    const label = addLine(tagged.text, emotion, false);
    const n = ++lineNo;
    labels.set(n, label);
    faceLink.send({ type: "line", line: n, emotion: emotion || "", rate: RATE });
    try {
      const resp = await fetch("/v1/audio/speech", {
        method: "POST", headers: { "Content-Type": "application/json" }, signal: t.abort.signal,
        body: JSON.stringify({ model: g, input: tagged.text, voice: await voiceParam(), response_format: "pcm", stream: true }),
      });
      if (!resp.ok) {
        let msg = `${resp.status} ${resp.statusText}`;
        try { msg = (await resp.json()).error.message || msg; } catch {}
        throw new Error(msg);
      }
      const reader = resp.body.getReader();
      const even = new Even();
      let first = true;
      for (;;) {
        const { value, done } = await reader.read();
        if (done || t.stopped) break;
        const bytes = even.take(value);
        if (!bytes.length) continue;
        faceLink.sendBytes(bytes);
        const when = voice.push(bytes);
        if (first) { sched.begin(n, when.start); first = false; }
        sched.extend(n, when.end);
      }
    } finally {
      faceLink.send({ type: "end", line: n });
      sched.finish(n);
    }
  }

  // speak says what pieces of text bring, sentence by sentence as they
  // come: the voice starts on the first.
  async function speak(pieces, t, user) {
    const g = await ready();
    if (t.stopped) return; // stopped while her engines loaded
    t.group = g;
    if (user) {
      // Until her first sentence comes, she is working it out.
      faceLink.send({ type: "thinking", on: true });
      pieces = agent(t, user);
    }
    const cut = new Sentences();
    for await (const chunk of pieces) {
      for (const p of cut.push(chunk)) { if (t.stopped) return; await sayPiece(p, t, g); }
    }
    for (const p of cut.flush()) { if (t.stopped) return; await sayPiece(p, t, g); }
  }

  // interrupt stops everything of the turn at once: the requests, the
  // voice, and the face's line.
  function interrupt() {
    if (turn) { turn.stopped = true; turn.abort.abort(); turn = null; }
    voice.stop();
    sched.drop();
    faceLink.send({ type: "silence" });
    stop.hidden = true;
  }

  async function run(pieces, user) {
    interrupt();
    voice.open(); // within the click: a browser lets sound start only so
    const t = { stopped: false, abort: new AbortController() };
    turn = t;
    stop.hidden = false; // Send stays: sending again interrupts her
    try {
      await speak(pieces, t, user);
    } catch (err) {
      if (!t.stopped) setStatus(err.name === "AbortError" ? "Stopped." : err.message, true);
    }
    // A turn cut short leaves the face to the turn after it.
    if (!t.stopped) faceLink.send({ type: "thinking", on: false });
    if (turn === t) {
      // Stop goes once she has finished speaking.
      setTimeout(() => { if (turn === t) { turn = null; stop.hidden = true; } }, Math.max(0, voice.at - voice.open().currentTime) * 1000);
    }
  }

  async function* once(s) { yield s; }

  // The conversation, as the agent sees it.
  const messages = [];
  fresh.addEventListener("click", () => { interrupt(); messages.length = 0; lines.replaceChildren(); setStatus("A new conversation."); });

  // agent streams the agent's answer to the conversation, as text pieces;
  // what it says is kept in the conversation, cut where it was interrupted.
  async function* agent(t, user) {
    const golem = agentSel.value !== URL_AGENT;
    const system = systemIn.value.trim() + (golem && emotions.length ? "\n\n" + emotionInstructions : "");
    messages.push(user);
    const said = { role: "assistant", content: "" };
    const body = { stream: true, messages: [{ role: "system", content: system }, ...messages] };
    let url = "/v1/chat/completions";
    if (golem) body.model = t.group;
    else {
      const base = urlIn.value.trim().replace(/\/+$/, "");
      if (!/^https?:/.test(base)) throw new Error("Give the agent's address, http(s) and all, in the Agent card.");
      url = base + "/chat/completions";
      if (urlModel.value.trim()) body.model = urlModel.value.trim();
    }
    let resp;
    try {
      resp = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: t.abort.signal });
    } catch (err) {
      messages.pop();
      if (err.name === "AbortError") throw err;
      throw new Error(golem ? `The agent did not answer: ${err.message}` :
        `${url} did not answer the page. It must be running, and allow this page's origin (${location.origin}) with CORS, or be served from it.`);
    }
    if (!resp.ok) {
      messages.pop();
      let msg = `${resp.status} ${resp.statusText}`;
      try { msg = (await resp.json()).error.message || msg; } catch {}
      throw new Error(`The agent refused: ${msg}`);
    }
    // An answer with no text is no turn: the conversation keeps neither it
    // nor the question, and the page says why she is silent.
    const empty = () => {
      messages.splice(messages.length - 1, 1);
      return new Error("The agent answered no text: it may write only reasoning, or answer in another shape than OpenAI's.");
    };
    if (!(resp.headers.get("Content-Type") || "").includes("text/event-stream")) {
      // An agent that does not stream answers all at once: she speaks once
      // it has.
      const j = await resp.json();
      said.content = ((j.choices || [])[0] || {}).message?.content || "";
      if (!said.content) throw empty();
      messages.push(said);
      yield said.content;
      return;
    }
    messages.push(said);
    for await (const { data } of sse(resp)) {
      if (data === "[DONE]") break;
      const chunk = JSON.parse(data);
      if (chunk.error) throw new Error(chunk.error.message);
      const d = chunk.choices && chunk.choices[0] && chunk.choices[0].delta;
      if (!d || !d.content) continue;
      said.content += d.content;
      yield d.content;
    }
    if (!said.content) { messages.pop(); throw empty(); }
  }

  // ask sends what the person said to the agent and speaks its answer.
  function ask(user, shown) {
    lines.append(el("p", { class: "avatar-you" }, shown));
    run(null, user);
  }
  say.addEventListener("click", () => {
    const s = text.value.trim();
    if (!s) return;
    text.value = "";
    if (agentSel.value) ask({ role: "user", content: s }, s);
    else run(once(s));
  });

  // Hold to talk: pressing interrupts her, letting go sends what was said.
  const ears = new Ears();
  let holding = false;
  talk.addEventListener("pointerdown", async (ev) => {
    ev.preventDefault();
    if (holding) return;
    holding = true;
    interrupt();
    voice.open();
    talk.classList.add("on"); talk.textContent = "Listening…";
    try {
      // The transcriber must be in the card before the bridge opens.
      if (earsSel.value === "transcribed") await ready();
      await ears.start(earsSel.value === "transcribed" ? group() : "");
    } catch (err) {
      holding = false; talk.classList.remove("on"); talk.textContent = "Talk";
      ears.cancel();
      setStatus(/Permission|NotAllowed|secure/i.test(err.message + err.name) ? `No microphone: ${err.message}. The page needs localhost or HTTPS to use one.` : err.message, true);
    }
  });
  const letGo = async () => {
    if (!holding) return;
    holding = false;
    talk.classList.remove("on"); talk.textContent = "Talk";
    try {
      const heard = await ears.stop();
      if (heard.wav) {
        if (heard.seconds < 0.3) return;
        const b64 = await new Promise((ok) => { const r = new FileReader(); r.onload = () => ok(String(r.result).split(",")[1]); r.readAsDataURL(heard.wav); });
        ask({ role: "user", content: [{ type: "input_audio", input_audio: { data: b64, format: "wav" } }] }, `(${heard.seconds.toFixed(1)} s of voice)`);
      } else if (heard.text) {
        ask({ role: "user", content: heard.text }, heard.text);
      } else {
        setStatus("Nothing was heard.");
      }
    } catch (err) { setStatus(err.message, true); }
  };
  talk.addEventListener("pointerup", letGo);
  talk.addEventListener("pointercancel", letGo);
  talk.addEventListener("pointerleave", letGo);
  text.addEventListener("keydown", (ev) => { if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); say.click(); } });
  stop.addEventListener("click", interrupt);

  // A picture dropped is checked here, then by the server; refused, the
  // face keeps the one it has.
  let restoring = false;
  drop.onchange = async (blob) => {
    if (restoring || !blob) return;
    const prev = picture;
    try {
      const bmp = await createImageBitmap(blob);
      const c = new OffscreenCanvas(bmp.width, bmp.height);
      const g2 = c.getContext("2d");
      g2.drawImage(bmp, 0, 0);
      const why = checkPicture(g2.getImageData(0, 0, bmp.width, bmp.height).data, bmp.width, bmp.height);
      if (why) throw new Error(why);
      const png = blob.type === "image/png" ? await blob.arrayBuffer() : await (await c.convertToBlob({ type: "image/png" })).arrayBuffer();
      const next = { png, high: null, name: blob.name || "your picture" };
      if (faceLink.live()) await faceLink.picture(next);
      picture = next;
      credit.textContent = next.name;
      back.hidden = false;
      pictureNote.textContent = "";
    } catch (err) {
      pictureNote.textContent = err.message;
      pictureNote.className = "error";
      restoring = true;
      drop.set(null);
      restoring = false;
      picture = prev;
    }
  };
  back.addEventListener("click", async () => {
    if (!morgane) return;
    try { if (faceLink.live()) await faceLink.picture(morgane); } catch (err) { pictureNote.textContent = err.message; return; }
    picture = morgane;
    credit.textContent = "Morgane · Generated with Krea 2";
    back.hidden = true;
    restoring = true; drop.set(null); restoring = false;
  });

  fillEngines();
  refreshEngines = fillEngines;
  // Morgane shows at once, still; she comes alive by herself when her
  // engines are in the card already, and otherwise with the first line, so
  // that opening the tab takes the card from no one.
  if (chosenModel("face")) {
    Promise.all([fetchBytes("/studio/face/morgane.png"), fetchBytes("/studio/face/morgane_hd.png").catch(() => null)])
      .then(([png, high]) => { morgane = morgane || { png, high, name: "Morgane" }; if (!picture) { picture = morgane; still(picture); } })
      .catch((err) => setStatus(err.message, true));
  }
  const wake = (c) => {
    if (c.state !== "ready" || turn || faceLink.live() || !chosenModel("face")) return;
    const ids = group().split("+");
    if (ids.every((id) => (c.members && c.members.length ? c.members : [c.id]).includes(id))) ready().catch(() => {});
  };
  onEvent("child", wake);
  wake(childState());
  onEvent("catalog", () => setTimeout(fillEngines));
  if (chosenModel("face") && speechSel.value) setStatus("Write something for her to say, below.");
}

let refreshEngines = () => {};
document.addEventListener("change", (ev) => { if (ev.target.name === "model") setTimeout(() => refreshEngines()); });

registerTab({ id: "face", family: "face", mount, fill: () => {} });
