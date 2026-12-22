// The microphone, transcribed live: shared by the Avatar and Voice tabs.

import { api } from "./studio.js";
import { RATE, toInt16, wavBlob, pieces as cutRuns } from "./audio.js";

// Ears hears the microphone while the button is held: the samples at 24 kHz,
// kept for the model that hears them itself and sent as they come to the
// live transcription, whose words it returns when the button is let go.
export class Ears {
  // heard is told the text so far, level each piece's peak, 0 to 1.
  constructor({ heard, level } = {}) { this.heard = heard; this.level = level; this.stream = null; this.ctx = null; this.runs = []; this.on = false; this.session = null; }

  async start(transcribeModel) {
    this.runs = [];
    if (!this.stream) {
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
      this.ctx = new AudioContext({ sampleRate: RATE });
      await this.ctx.audioWorklet.addModule("/static/pcm-worklet.js");
      const tap = new AudioWorkletNode(this.ctx, "pcm-tap");
      tap.port.onmessage = (e) => { if (this.on) { if (this.level) this.level(peak(e.data)); this.runs.push(e.data); if (this.session) this.session.pending.push(e.data); } };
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
    if (this.session !== s) { // given up while the model loaded
      fetch(`/studio/api/listen/${s.id}/end`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      return;
    }
    s.done = new Promise((ok, fail) => {
      s.es = new EventSource(`/studio/api/listen/${s.id}/events`);
      s.es.onmessage = (m) => {
        const d = JSON.parse(m.data);
        if (d.text !== undefined) { s.text += d.text; if (this.heard && (this.session === s || s.ending)) this.heard(s.text); }
        else if (d.final !== undefined) { s.es.close(); ok(d.final); }
        else if (d.error !== undefined) { s.es.close(); fail(new Error(d.error)); }
      };
      s.es.onerror = () => { if (s.es.readyState === EventSource.CLOSED) fail(new Error("The transcription stopped.")); };
    });
    s.done.catch(() => {}); // told to whoever calls stop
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
    s.ending = true;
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

  // sound is what was heard since start, in seconds and as a WAV.
  sound() { return { seconds: this.runs.reduce((a, r) => a + r.length, 0) / RATE, wav: wavBlob(this.runs.map((r) => toInt16(r))) }; }

  // release lets the microphone go, and the browser's light with it.
  release() {
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    if (this.ctx) this.ctx.close();
    this.stream = this.ctx = null;
  }
}

function peak(samples) {
  let p = 0;
  for (const v of samples) p = Math.max(p, Math.abs(v));
  return p;
}
