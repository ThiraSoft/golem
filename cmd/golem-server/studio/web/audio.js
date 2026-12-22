// Audio helpers shared by the Speech and Listen tabs: 16-bit PCM, WAV, clips.

export const RATE = 24000;

// wavBlob wraps 16-bit mono PCM bytes in a WAV with its real sizes.
export function wavBlob(chunks, rate = RATE) {
  const n = chunks.reduce((a, c) => a + c.length, 0);
  const h = new DataView(new ArrayBuffer(44));
  const s = (o, t) => [...t].forEach((c, i) => h.setUint8(o + i, c.charCodeAt(0)));
  s(0, "RIFF"); h.setUint32(4, 36 + n, true); s(8, "WAVE"); s(12, "fmt ");
  h.setUint32(16, 16, true); h.setUint16(20, 1, true); h.setUint16(22, 1, true);
  h.setUint32(24, rate, true); h.setUint32(28, rate * 2, true); h.setUint16(32, 2, true); h.setUint16(34, 16, true);
  s(36, "data"); h.setUint32(40, n, true);
  return new Blob([h, ...chunks], { type: "audio/wav" });
}

// toInt16 turns samples in [-1, 1] into 16-bit little-endian bytes.
export function toInt16(f32) {
  const out = new Uint8Array(f32.length * 2);
  const v = new DataView(out.buffer);
  for (let i = 0; i < f32.length; i++) v.setInt16(2 * i, Math.max(-32768, Math.min(32767, Math.round(f32[i] * 32768))), true);
  return out;
}

// toFloat reads 16-bit little-endian bytes (an even count) as samples.
export function toFloat(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Float32Array(bytes.byteLength >> 1);
  for (let i = 0; i < out.length; i++) out[i] = v.getInt16(2 * i, true) / 32768;
  return out;
}

// decode24k decodes any recording the browser reads into 24 kHz mono.
export async function decode24k(blob) {
  const raw = await blob.arrayBuffer();
  const decoded = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(raw);
  const off = new OfflineAudioContext(1, Math.ceil(decoded.duration * RATE), RATE);
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination); // a mono destination mixes the channels down
  src.start();
  return (await off.startRendering()).getChannelData(0);
}

// clipFrom decodes any recording the browser reads into 24 kHz mono, and
// returns its seconds and the WAV as a data URL, which the server takes as
// a voice.
export async function clipFrom(blob) {
  const mono = await decode24k(blob);
  const wav = wavBlob([toInt16(mono)]);
  const url = await new Promise((res) => { const r = new FileReader(); r.onload = () => res(r.result); r.readAsDataURL(wav); });
  return { seconds: mono.length / RATE, dataURL: url };
}

// pieces joins runs of samples and cuts them into pieces of at most n: a
// backlog (what was said while a model loaded) must not go as one post the
// bridge would refuse.
export function pieces(runs, n) {
  const total = runs.reduce((a, r) => a + r.length, 0);
  const all = new Float32Array(total);
  let o = 0;
  for (const r of runs) { all.set(r, o); o += r.length; }
  const out = [];
  for (let i = 0; i < total; i += n) out.push(all.subarray(i, Math.min(i + n, total)));
  return out;
}

// Player schedules PCM pieces back to back as they arrive.
export class Player {
  constructor() {
    this.ctx = new AudioContext(); this.at = 0; this.carry = null;
    this.out = this.ctx.createAnalyser();
    this.out.fftSize = 1024;
    this.out.connect(this.ctx.destination);
    this.wave = new Float32Array(this.out.fftSize);
  }
  // level is the peak of what plays now, 0 to 1.
  level() {
    this.out.getFloatTimeDomainData(this.wave);
    let p = 0;
    for (const v of this.wave) p = Math.max(p, Math.abs(v));
    return p;
  }
  push(bytes) {
    if (this.carry) { const b = new Uint8Array(this.carry.length + bytes.length); b.set(this.carry); b.set(bytes, this.carry.length); bytes = b; this.carry = null; }
    if (bytes.length & 1) { this.carry = bytes.slice(-1); bytes = bytes.slice(0, -1); }
    if (!bytes.length) return;
    const f = toFloat(bytes);
    const buf = this.ctx.createBuffer(1, f.length, RATE);
    buf.copyToChannel(f, 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.out);
    this.at = Math.max(this.at, this.ctx.currentTime + 0.05);
    src.start(this.at);
    this.at += buf.duration;
  }
  // remaining is how long what is scheduled still plays, in seconds.
  remaining() { return Math.max(0, this.at - this.ctx.currentTime); }
  close() { if (this.ctx.state !== "closed") this.ctx.close(); }
}
