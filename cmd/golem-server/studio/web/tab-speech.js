import { addRecord } from "./history.js";
import { registerTab, chosenModel, api, downloadBlob, el, card, field, empty } from "./studio.js";
import { RATE, wavBlob, clipFrom, Player } from "./audio.js";

const CLONE = "\u0000clip";

function mount({ output, bar, settings }) {
  const text = el("textarea", { id: "sp-text", rows: 1, placeholder: "What to say: Bonjour, je suis golem.", "aria-label": "What to say" });
  const voice = el("select", { id: "sp-voice" });
  const lang = el("select", { id: "sp-lang" });
  const speed = el("input", { id: "sp-speed", type: "range", min: 0.5, max: 3, step: 0.05, value: 1 });
  const speedShown = el("span", { class: "figure-inline" }, "1.00×");
  const format = el("select", { id: "sp-format" }, el("option", { value: "wav" }, "WAV"), el("option", { value: "pcm" }, "Raw PCM, 24 kHz 16-bit"));
  const clipFile = el("input", { id: "sp-clip", type: "file", accept: "audio/*" });
  const record = el("button", { class: "quiet", type: "button" }, "Record a clip");
  const clipInfo = el("p", { class: "empty" }, "No clip yet.");
  const clipText = el("input", { id: "sp-clip-text", type: "text", placeholder: "What the clip says, word for word" });
  const clipTextRow = el("div", { class: "row" }, el("div", { class: "wide" }, el("label", { for: "sp-clip-text" }, "Words of the clip"), clipText));
  const cloneBox = card("Voice to clone",
    field("A recording of the voice", clipFile), record, clipInfo, clipTextRow);
  const langRow = field("Language", lang);
  const speak = el("button", { class: "act" }, "Speak");
  const stop = el("button", { class: "quiet", hidden: true }, "Stop");
  const out = el("div", { class: "speech-out" }, empty("Nothing said yet", "Write it in the bar below, then Speak."));

  let clip = null; // { seconds, dataURL }
  let entry = null;

  const bounds = () => (entry && entry.clip_seconds) || [5, 30];
  const showClip = () => {
    if (!clip) { clipInfo.textContent = `No clip yet: ${bounds()[0]} to ${bounds()[1]} seconds of one voice.`; clipInfo.className = "empty"; return; }
    const [lo, hi] = bounds();
    const ok = clip.seconds >= lo && clip.seconds <= hi;
    clipInfo.textContent = `${clip.seconds.toFixed(1)} s` + (ok ? "" : `: the voice is taken from ${lo} to ${hi} seconds`);
    clipInfo.className = ok ? "figure-note" : "error";
  };
  const refresh = () => {
    entry = chosenModel("speech");
    const voices = (entry && entry.voices) || [];
    const opts = voices.map((v) => el("option", { value: v }, v));
    if (entry && entry.clone) opts.push(el("option", { value: CLONE }, "Clone from a clip"));
    voice.replaceChildren(...opts);
    if (entry && entry.default_voice) voice.value = entry.default_voice;
    const langs = (entry && entry.languages) || [];
    lang.replaceChildren(...langs.map((l) => el("option", { value: l }, l)));
    if (langs.includes("french")) lang.value = "french";
    langRow.hidden = langs.length < 2;
    cloneBox.hidden = voice.value !== CLONE;
    clipTextRow.hidden = !(entry && entry.needs_voice_text);
    speak.disabled = !entry;
    showClip();
  };
  voice.addEventListener("change", () => { cloneBox.hidden = voice.value !== CLONE; });
  speed.addEventListener("input", () => { speedShown.textContent = `${(+speed.value).toFixed(2)}×`; });

  clipFile.addEventListener("change", async () => {
    if (!clipFile.files[0]) return;
    try { clip = await clipFrom(clipFile.files[0]); } catch (err) { clip = null; clipInfo.textContent = `Unreadable recording: ${err.message}`; clipInfo.className = "error"; return; }
    showClip();
  });

  let recorder = null;
  record.addEventListener("click", async () => {
    if (recorder) { recorder.stop(); return; }
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); } catch (err) {
      clipInfo.textContent = `No microphone: ${err.message}`; clipInfo.className = "error"; return;
    }
    const parts = [];
    recorder = new MediaRecorder(stream);
    const started = performance.now();
    const tick = setInterval(() => {
      const s = (performance.now() - started) / 1000;
      clipInfo.textContent = `Recording, ${s.toFixed(0)} s`;
      if (s >= bounds()[1]) recorder.stop();
    }, 250);
    recorder.ondataavailable = (e) => parts.push(e.data);
    recorder.onstop = async () => {
      clearInterval(tick);
      stream.getTracks().forEach((t) => t.stop());
      recorder = null;
      record.textContent = "Record a clip";
      try { clip = await clipFrom(new Blob(parts)); } catch (err) { clip = null; }
      showClip();
    };
    recorder.start();
    record.textContent = "Stop recording";
  });

  let abort = null;
  let player = null;
  // Stop ends the request and silences what was already scheduled: the
  // model runs ahead of the voice, by seconds.
  stop.addEventListener("click", () => { if (abort) abort.abort(); if (player) player.close(); });

  speak.addEventListener("click", async () => {
    const input = text.value.trim();
    if (!input || !entry) return;
    const body = { model: entry.id, input, response_format: "pcm", stream: true, speed: +speed.value };
    if (voice.value === CLONE) {
      if (!clip) { clipInfo.textContent = "Choose or record a clip first."; clipInfo.className = "error"; return; }
      body.voice = clip.dataURL;
      if (entry.needs_voice_text) body.voice_text = clipText.value.trim();
    } else {
      body.voice = voice.value;
    }
    if (!langRow.hidden) body.lang_code = lang.value;
    abort = new AbortController();
    speak.disabled = true; stop.hidden = false;
    out.replaceChildren(el("p", { class: "empty" }, `Waiting for ${entry.name}…`));
    player = new Player();
    const mine = player;
    const chunks = [];
    let bytes = 0;
    const start = performance.now();
    let first = 0;
    try {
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
        if (!first) { first = performance.now(); out.replaceChildren(el("p", { class: "empty" }, "Speaking…")); }
        chunks.push(value);
        bytes += value.length;
        mine.push(value);
      }
      const end = performance.now();
      const audio = bytes / 2 / RATE;
      // Speed from the first sound on: what comes before it is the model
      // loading and the clip being listened to, shown apart.
      const wall = (end - first) / 1000;
      const blob = format.value === "pcm" ? new Blob(chunks, { type: "application/octet-stream" }) : wavBlob(chunks);
      const name = `golem-speech-${Date.now()}.${format.value === "pcm" ? "pcm" : "wav"}`;
      const wav = wavBlob(chunks);
      const replay = el("audio", { controls: true, src: URL.createObjectURL(wav) });
      const rtf = `${(audio * body.speed / wall).toFixed(1)}× real time`;
      const params = { input, voice: voice.value === CLONE ? "a cloned clip" : voice.value, lang_code: body.lang_code, speed: body.speed, format: format.value };
      const inputs = {};
      if (voice.value === CLONE) {
        inputs.clip = await (await fetch(clip.dataURL)).blob();
        params.clip_seconds = clip.seconds;
        if (body.voice_text) params.voice_text = body.voice_text;
      }
      addRecord({ family: "speech", model: entry.id, params, inputs,
        figures: [["", rtf], ["first sound", `${((first - start) / 1000).toFixed(2)} s`]],
        output: { type: "audio", name: name.replace(/\.pcm$/, ".wav"), blob: wav } });
      out.replaceChildren(
        el("div", {},
          // At another speed the audio is stretched after the model: its
          // speed is the speech it made, before the stretch.
          el("p", { class: "figure" }, rtf,
            el("small", {}, `${audio.toFixed(2)} s of speech, made in ${wall.toFixed(2)} s after the first sound, which came ${((first - start) / 1000).toFixed(2)} s after the request; voice ${resp.headers.get("X-Voice-Used") || "?"}`)),
          replay,
          el("div", { class: "row" }, el("button", { class: "quiet", onclick: () => downloadBlob(blob, name) }, format.value === "pcm" ? "Download PCM" : "Download WAV"))));
    } catch (err) {
      out.replaceChildren(el("p", { class: "error" }, err.name === "AbortError" ? "Stopped." : err.message));
    }
    // The context goes once what is scheduled has played.
    setTimeout(() => mine.close(), mine.remaining() * 1000 + 1000);
    speak.disabled = false; stop.hidden = true; abort = null;
  });

  output.append(out);
  bar.append(text, speak, stop);
  settings.append(card("Voice", el("div", { class: "fields" }, field("Voice", voice), langRow),
    el("div", { class: "field" }, el("label", { for: "sp-speed" }, "Speed ", speedShown), speed), field("Download as", format)), cloneBox);
  refresh();
  refreshChosen = refresh;
  filler = async (params, inputs) => {
    text.value = params.input || "";
    if (inputs.clip) {
      const dataURL = await new Promise((ok) => { const f = new FileReader(); f.onload = () => ok(f.result); f.readAsDataURL(inputs.clip); });
      clip = { seconds: params.clip_seconds || 0, dataURL };
      if ([...voice.options].some((o) => o.value === CLONE)) voice.value = CLONE;
      if (params.voice_text) clipText.value = params.voice_text;
    } else if ([...voice.options].some((o) => o.value === params.voice)) {
      voice.value = params.voice;
    }
    if (params.lang_code && [...lang.options].some((o) => o.value === params.lang_code)) lang.value = params.lang_code;
    if (params.speed) { speed.value = params.speed; speedShown.textContent = `${(+speed.value).toFixed(2)}×`; }
    if (params.format) format.value = params.format;
    cloneBox.hidden = voice.value !== CLONE;
    showClip();
  };
}

let filler = () => {};

let refreshChosen = () => {};
document.addEventListener("change", (ev) => { if (ev.target.name === "model") setTimeout(() => refreshChosen()); });

registerTab({ id: "speech", family: "speech", mount, fill: (p, i) => filler(p, i) });
