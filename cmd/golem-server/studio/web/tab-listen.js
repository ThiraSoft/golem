import { registerTab, chosenModel, api, downloadBlob, el } from "./studio.js";
import { RATE, toInt16, pieces } from "./audio.js";

// The microphone goes to the studio in pieces of 200 ms: a browser cannot
// stream a request body over HTTP/1.1, so the studio holds the one stream
// to the model and relays its words as events.
const PIECE_MS = 200;

function mount(work) {
  const start = el("button", { class: "act" }, "Listen");
  const stop = el("button", { class: "quiet", hidden: true }, "Stop");
  const status = el("p", { class: "empty" }, "The microphone stays off until you press Listen.");
  const transcript = el("div", { class: "transcript" });
  const figures = el("div", {});
  const save = el("button", { class: "quiet", hidden: true }, "Download text");

  let session = null; // { id, ctx, stream, es, timer, pending, sent, stopAt }
  let finalText = "";

  const send = async (s, pcm) => {
    const r = await fetch(`/studio/api/listen/${s.id}/audio`, { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: pcm });
    if (!r.ok && r.status !== 410) throw new Error(`${r.status} ${r.statusText}`);
  };

  const teardown = (s) => {
    clearInterval(s.timer);
    if (s.stream) s.stream.getTracks().forEach((t) => t.stop());
    if (s.ctx) s.ctx.close();
  };

  const finish = (msg) => {
    if (session) { teardown(session); session.es && session.es.close(); }
    session = null;
    start.disabled = false; stop.hidden = true;
    if (msg) status.replaceChildren(el("span", { class: "error" }, msg));
  };

  start.addEventListener("click", async () => {
    const entry = chosenModel("listen");
    if (!entry || session) return;
    start.disabled = true;
    transcript.replaceChildren();
    figures.replaceChildren();
    save.hidden = true;
    finalText = "";
    status.textContent = `Waiting for ${entry.name}…`;
    const s = { pending: [], sent: 0, words: [] };
    session = s;
    try {
      s.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
    } catch (err) {
      finish(`No microphone: ${err.message}. The page needs localhost or HTTPS to use one.`);
      return;
    }
    // The microphone is heard from now on, while the model may still be
    // loading: what is said meanwhile waits here and goes first.
    s.ctx = new AudioContext({ sampleRate: RATE });
    await s.ctx.audioWorklet.addModule("/static/pcm-worklet.js");
    const src = s.ctx.createMediaStreamSource(s.stream);
    const tap = new AudioWorkletNode(s.ctx, "pcm-tap");
    tap.port.onmessage = (e) => s.pending.push(e.data);
    src.connect(tap);
    status.textContent = `Listening; waiting for ${entry.name}…`;
    let opened;
    try {
      opened = await (await api(`/studio/api/listen?model=${encodeURIComponent(entry.id)}`, { body: {} })).json();
    } catch (err) {
      finish(err.message.includes("already") || err.message.includes("another") ? "Another transcription is running." : err.message);
      return;
    }
    if (session !== s) return;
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
        const audio = s.sent / 2 / RATE;
        const latency = s.stopAt ? (performance.now() - s.stopAt) / 1000 : 0;
        figures.replaceChildren(el("p", { class: "figure" }, `${latency.toFixed(2)} s`,
          el("small", {}, `from the end of speech to the final text, for ${audio.toFixed(1)} s of audio`)));
        save.hidden = !d.final;
        s.es.close();
        finish();
        status.textContent = "Done.";
      } else if (d.error !== undefined) {
        s.es.close();
        finish(d.error === "cancelled" ? "Ended from the studio." : d.error);
      }
    };
    s.es.onerror = () => { if (session === s && s.es.readyState === EventSource.CLOSED) finish("The transcription stopped."); };

    const begun = performance.now();
    // One piece at a time, in order: the next waits for the last.
    let chain = Promise.resolve();
    s.flush = () => {
      if (!s.pending.length) return chain;
      // A second at most a post: the backlog of a model change goes in
      // several, one after the other.
      for (const piece of pieces(s.pending, RATE)) {
        const pcm = toInt16(piece);
        s.sent += pcm.length;
        chain = chain.then(() => send(s, pcm));
      }
      s.pending = [];
      chain = chain.catch((err) => finish(err.message));
      return chain;
    };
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
    clearInterval(s.timer);
    s.stream.getTracks().forEach((t) => t.stop());
    await s.flush();
    s.stopAt = performance.now();
    status.textContent = "Finishing the last words…";
    await fetch(`/studio/api/listen/${s.id}/end`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  });

  save.addEventListener("click", () => downloadBlob(new Blob([finalText + "\n"], { type: "text/plain" }), `golem-transcript-${Date.now()}.txt`));

  work.append(el("div", { class: "row" }, start, stop), status, transcript, figures, el("div", { class: "row" }, save));
}

registerTab({ id: "listen", family: "listen", mount });
