import { addRecord } from "./history.js";
import { registerTab, chosenModel, api, downloadBlob, el, card } from "./studio.js";
import { RATE, toInt16, pieces, decode24k } from "./audio.js";

// The audio goes to the studio in pieces: a browser cannot stream a request
// body over HTTP/1.1, so the studio holds the one stream to the model and
// relays its words as events. The microphone is sent every 200 ms; a file
// goes a second at a time, as fast as the model takes it, which is what
// measures the model's speed.
const PIECE_MS = 200;

function mount({ output, bar, settings }) {
  const start = el("button", { class: "act" }, "Listen to the microphone");
  const stop = el("button", { class: "quiet", hidden: true }, "Stop");
  const file = el("input", { id: "ls-file", type: "file", accept: "audio/*", hidden: true });
  const pickFile = el("button", { class: "quiet", type: "button", onclick: () => file.click() }, "Transcribe a file");
  const status = el("p", { class: "empty" }, "The microphone stays off until you press Listen.");
  const transcript = el("div", { class: "transcript" });
  const figures = el("div", {});
  const save = el("button", { class: "quiet", hidden: true }, "Download text");

  let session = null;
  let finalText = "";

  const send = async (s, pcm) => {
    // A session ended (from the studio, by an error, by Stop) sends nothing
    // more: its leftover posts would only bring back 404s.
    if (session !== s || s.cut) return;
    const r = await fetch(`/studio/api/listen/${s.id}/audio`, { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: pcm });
    if (!r.ok && r.status !== 410) throw new Error(`${r.status} ${r.statusText}`);
  };

  const finish = (msg) => {
    const s = session;
    session = null;
    if (s) {
      clearInterval(s.timer);
      if (s.stream) s.stream.getTracks().forEach((t) => t.stop());
      if (s.ctx && s.ctx.state !== "closed") s.ctx.close();
      if (s.es) s.es.close();
    }
    start.disabled = false; file.disabled = pickFile.disabled = false; stop.hidden = true;
    if (msg) status.replaceChildren(el("span", { class: "error" }, msg));
  };

  const begin = (entry) => {
    transcript.replaceChildren();
    figures.replaceChildren();
    save.hidden = true;
    finalText = "";
    start.disabled = true; file.disabled = pickFile.disabled = true;
    const s = { pending: [], sent: 0, words: [], chain: Promise.resolve(), entry, source: "the microphone" };
    session = s;
    return s;
  };

  // open starts the session and shows its words; onFinal gets the figure.
  const open = async (s, entry, onFinal) => {
    let opened;
    try {
      opened = await (await api(`/studio/api/listen?model=${encodeURIComponent(entry.id)}`, { body: {} })).json();
    } catch (err) {
      finish(err.status === 409 ? "Another transcription is running." : err.message);
      return false;
    }
    if (session !== s) return false;
    s.id = opened.id;
    s.es = new EventSource(`/studio/api/listen/${s.id}/events`);
    s.es.onmessage = (m) => {
      const d = JSON.parse(m.data);
      if (d.text !== undefined) {
        s.words.push(d.text);
        transcript.replaceChildren(el("span", { class: "partial" }, s.words.join("")));
      } else if (d.final !== undefined) {
        finalText = d.final;
        transcript.replaceChildren(el("span", {}, d.final || "(nothing heard)"));
        const fig = onFinal(s.sent / 2 / RATE);
        figures.replaceChildren(fig);
        if (d.final) {
          addRecord({ family: "listen", model: s.entry.id, params: { source: s.source },
            figures: [["", fig.firstChild ? fig.firstChild.textContent : ""], ["", `${(s.sent / 2 / RATE).toFixed(1)} s of audio`]],
            output: { type: "text", name: `golem-transcript-${Date.now()}.txt`, text: d.final + "\n" } });
        }
        save.hidden = !d.final;
        finish();
        status.textContent = "Done.";
      } else if (d.error !== undefined) {
        finish(d.error === "cancelled" ? "Ended from the studio." : d.error);
      }
    };
    s.es.onerror = () => { if (session === s && s.es.readyState === EventSource.CLOSED) finish("The transcription stopped."); };
    return true;
  };

  // queue sends samples a second at most a post, one post after the other.
  const queue = (s, runs) => {
    for (const piece of pieces(runs, RATE)) {
      const pcm = toInt16(piece);
      s.sent += pcm.length;
      s.chain = s.chain.then(() => send(s, pcm));
    }
    s.chain = s.chain.catch((err) => { if (session === s) finish(err.message); });
    return s.chain;
  };

  // queueFile sends a file a second at a time, each second converted only
  // when its turn comes: an hour of audio is not copied three times over.
  const queueFile = (s, samples) => {
    for (let i = 0; i < samples.length; i += RATE) {
      s.chain = s.chain.then(() => {
        if (session !== s || s.cut) return;
        const pcm = toInt16(samples.subarray(i, Math.min(i + RATE, samples.length)));
        s.sent += pcm.length;
        return send(s, pcm);
      });
    }
    s.chain = s.chain.catch((err) => { if (session === s) finish(err.message); });
    return s.chain;
  };

  start.addEventListener("click", async () => {
    const entry = chosenModel("listen");
    if (!entry || session) return;
    const s = begin(entry);
    status.textContent = `Waiting for ${entry.name}…`;
    try {
      s.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
    } catch (err) {
      finish(`No microphone: ${err.message}. The page needs localhost or HTTPS to use one.`);
      return;
    }
    // The microphone is heard from now on, while the model may still be
    // loading: what is said meanwhile waits here and goes first.
    try {
      s.ctx = new AudioContext({ sampleRate: RATE });
      await s.ctx.audioWorklet.addModule("/static/pcm-worklet.js");
      const src = s.ctx.createMediaStreamSource(s.stream);
      const tap = new AudioWorkletNode(s.ctx, "pcm-tap");
      tap.port.onmessage = (e) => s.pending.push(e.data);
      src.connect(tap);
    } catch (err) {
      finish(`The microphone could not be read at ${RATE / 1000} kHz: ${err.message}`);
      return;
    }
    status.textContent = `Listening; waiting for ${entry.name}…`;
    const ok = await open(s, entry, (audio) => s.stopAt
      ? el("p", { class: "figure" }, `${((performance.now() - s.stopAt) / 1000).toFixed(2)} s`,
        el("small", {}, `from the end of speech to the final text, for ${audio.toFixed(1)} s of audio`))
      : el("p", { class: "empty" }, `${audio.toFixed(1)} s of audio`));
    if (!ok) return;
    const begun = performance.now();
    s.flush = () => { const runs = s.pending; s.pending = []; return runs.length ? queue(s, runs) : s.chain; };
    s.timer = setInterval(() => {
      s.flush();
      status.textContent = `Listening, ${((performance.now() - begun) / 1000).toFixed(0)} s`;
    }, PIECE_MS);
    status.textContent = "Listening…";
    stop.hidden = false;
  });

  stop.addEventListener("click", async () => {
    const s = session;
    if (!s || !s.id) return;
    stop.hidden = true;
    if (s.file) {
      // A file stops where it is: what was sent is transcribed, the rest
      // is not sent.
      s.cut = true;
      await s.chain;
      status.textContent = "Finishing the last words…";
      await fetch(`/studio/api/listen/${s.id}/end`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      return;
    }
    clearInterval(s.timer);
    s.stream.getTracks().forEach((t) => t.stop());
    await s.flush();
    s.stopAt = performance.now();
    status.textContent = "Finishing the last words…";
    await fetch(`/studio/api/listen/${s.id}/end`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  });

  // A file is sent as fast as the model takes it: its speed is the model's.
  file.addEventListener("change", async () => {
    const entry = chosenModel("listen");
    const f = file.files[0];
    file.value = "";
    if (!entry || !f || session) return;
    const s = begin(entry);
    s.file = true;
    s.source = f.name;
    status.textContent = `Reading ${f.name}…`;
    let samples;
    try { samples = await decode24k(f); } catch (err) { finish(`Unreadable recording: ${err.message}`); return; }
    status.textContent = `Waiting for ${entry.name}…`;
    const ok = await open(s, entry, (audio) => {
      const wall = (performance.now() - s.begun) / 1000;
      return el("p", { class: "figure" }, `${(audio / wall).toFixed(1)}× real time`,
        el("small", {}, `${audio.toFixed(1)} s of audio transcribed in ${wall.toFixed(1)} s`));
    });
    if (!ok) return;
    s.begun = performance.now();
    status.textContent = `Transcribing ${f.name}…`;
    stop.hidden = false;
    await queueFile(s, samples);
    if (session === s && !s.cut) await fetch(`/studio/api/listen/${s.id}/end`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  });

  shower = (rec) => {
    if (session) return;
    finalText = rec.output.text.trimEnd();
    transcript.replaceChildren(el("span", {}, finalText));
    figures.replaceChildren(el("p", { class: "empty" }, `${rec.params.source}, ${(rec.figures || []).map(([, t]) => t).join(", ")}`));
    status.textContent = "From the history.";
    save.hidden = false;
  };

  save.addEventListener("click", () => downloadBlob(new Blob([finalText + "\n"], { type: "text/plain" }), `golem-transcript-${Date.now()}.txt`));

  output.append(status, transcript, figures, el("div", { class: "row" }, save));
  bar.append(start, pickFile, stop, file);
  settings.append(card("How it listens", el("p", { class: "empty" },
    "The microphone is sent every 200 ms and the words come back as they are heard. A file goes as fast as the model takes it, which measures its speed.")));
}

// fill shows a transcription from the history: there is nothing to run again
// without its audio.
function fill(params, inputs, rec) { shower(rec); }
let shower = () => {};

registerTab({ id: "listen", family: "listen", mount, fill });
