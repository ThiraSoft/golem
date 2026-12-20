// Music: YuE2, style tags and lyrics in, a stereo song out. The route is
// yue-server's: POST /synth queues the song, GET /job follows it, GET
// /job?result fetches it as multipart (the replay JSON, the WAV, the
// latents). A change of model waits for the song (the busy banner).
import { addRecord } from "./history.js";
import { registerTab, withModel, chosenModel, api, downloadBlob, el, card, field, choiceGrid, empty, secs } from "./studio.js";

const cots = [
  { value: "full", label: "Full", sub: "writes a score" }, { value: "melody", label: "Melody", sub: "melody only" },
  { value: "off", label: "Off", sub: "no score" },
];

const LYRICS = "[Verse]\nUnder the neon the city hums low\nEvery window a story I'll never know\n\n[Chorus]\nAnd we run, and we run, till the morning comes";

// shownURL gives the URL of the output on show, the one before it given back.
let shown = null;
function shownURL(blob) {
  if (shown) URL.revokeObjectURL(shown);
  shown = URL.createObjectURL(blob);
  return shown;
}

let filler = () => {};
let job = null; // { id, cancelled }

// parts splits a multipart body into { type, bytes }.
function parts(buf, boundary) {
  const bytes = new Uint8Array(buf);
  const enc = new TextEncoder();
  const find = (needle, from) => {
    outer: for (let i = from; i <= bytes.length - needle.length; i++) {
      for (let j = 0; j < needle.length; j++) if (bytes[i + j] !== needle[j]) continue outer;
      return i;
    }
    return -1;
  };
  const sep = enc.encode(`--${boundary}`), crlf2 = enc.encode("\r\n\r\n");
  const out = [];
  let at = find(sep, 0);
  while (at >= 0) {
    const head = at + sep.length;
    if (bytes[head] === 45 && bytes[head + 1] === 45) break; // the closing --
    const bodyAt = find(crlf2, head);
    if (bodyAt < 0) break;
    const headers = new TextDecoder().decode(bytes.subarray(head, bodyAt));
    const next = find(sep, bodyAt + 4);
    const end = next < 0 ? bytes.length : next - 2; // the CRLF before the boundary
    const type = (/content-type:\s*([^\r\n;]+)/i.exec(headers) || [])[1] || "";
    out.push({ type: type.trim(), bytes: bytes.slice(bodyAt + 4, end) });
    at = next;
  }
  return out;
}

// wavSeconds reads a WAV's length from its header.
function wavSeconds(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let rate = 0, block = 0, at = 12;
  while (at + 8 <= bytes.length) {
    const id = String.fromCharCode(...bytes.subarray(at, at + 4)), size = v.getUint32(at + 4, true);
    if (id === "fmt ") { rate = v.getUint32(at + 12, true); block = v.getUint16(at + 20, true); }
    if (id === "data") return rate && block ? Math.min(size, bytes.length - at - 8) / block / rate : 0;
    at += 8 + size + (size & 1);
  }
  return 0;
}

const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

function mount({ output, bar, settings }) {
  const made = el("div", { class: "made" }, empty("No song yet", "Give the style in the bar and the lyrics in their card, then Make. A song takes a while: the page says how long."));
  const style = el("textarea", { id: "mus-style", rows: 1, placeholder: "Style tags: indie pop, female vocals, warm, 110 BPM", "aria-label": "Style" });
  const go = el("button", { class: "act" }, "Make");
  const cancel = el("button", { class: "quiet", hidden: true }, "Cancel");
  const lyrics = el("textarea", { id: "mus-lyrics", rows: 10, placeholder: LYRICS });
  const cot = choiceGrid(cots, "full");
  const duration = el("input", { id: "mus-duration", type: "number", min: 10, max: 360, placeholder: "Auto" });
  const steps = el("input", { id: "mus-steps", type: "number", min: 1, max: 100, value: 32 });
  const seed = el("input", { id: "mus-seed", type: "number", placeholder: "Random" });
  const lmSeed = el("input", { id: "mus-lm-seed", type: "number", placeholder: "Random" });

  cancel.addEventListener("click", async () => {
    if (!job || !job.id) return;
    job.cancelled = true;
    cancel.disabled = true;
    try { await fetch(`/job?id=${encodeURIComponent(job.id)}&cancel`, { method: "POST" }); } catch {}
  });

  go.addEventListener("click", async () => {
    if (job || !chosenModel("music")) return;
    if (!style.value.trim()) { style.focus(); return; }
    const params = { style: style.value.trim(), lyrics: lyrics.value.trim() || LYRICS, cot: cot.get(), steps: +steps.value || 32, output_format: "wav16" };
    if (duration.value !== "") params.duration = +duration.value;
    if (seed.value !== "") params.seed = +seed.value;
    if (lmSeed.value !== "") params.lm_seed = +lmSeed.value;
    const mine = { id: null, cancelled: false };
    job = mine;
    go.disabled = true; cancel.hidden = false; cancel.disabled = false;
    const t0 = performance.now();
    const tick = () => `${Math.round((performance.now() - t0) / 1000)} s`;
    made.replaceChildren(el("p", { class: "stage-line" }, "Waiting for the model…"));
    try {
      const body = withModel("music", params);
      const r = await (await api("/synth", { body })).json();
      mine.id = r.id;
      for (;;) {
        await sleep(1000);
        const st = await (await api(`/job?id=${encodeURIComponent(mine.id)}`)).json();
        if (st.status === "done") break;
        if (st.status === "failed") throw new Error(st.error || "the song failed");
        if (st.status === "cancelled" || mine.cancelled) throw new Error("Cancelled.");
        made.replaceChildren(el("p", { class: "stage-line" }, `Making the song · ${tick()}`));
      }
      const resp = await api(`/job?id=${encodeURIComponent(mine.id)}&result`);
      const boundary = (/boundary=([^;]+)/.exec(resp.headers.get("Content-Type") || "") || [])[1];
      const got = parts(await resp.arrayBuffer(), boundary);
      const wav = got.find((p) => p.type === "audio/wav");
      const replay = got.find((p) => p.type === "application/json");
      if (!wav) throw new Error("The answer held no song.");
      const wall = (performance.now() - t0) / 1000;
      const seconds = wavSeconds(wav.bytes);
      const used = replay ? JSON.parse(new TextDecoder().decode(replay.bytes)) : {};
      const blob = new Blob([wav.bytes], { type: "audio/wav" });
      const name = `golem-song-${Date.now()}.wav`;
      const rtf = seconds ? `${(seconds / wall).toFixed(2)}× real time` : "";
      made.replaceChildren(
        el("audio", { controls: true, src: shownURL(blob) }),
        el("p", { class: "figure" }, secs(wall * 1000), el("small", {}, `${seconds.toFixed(1)} s of song${rtf ? `, ${rtf}` : ""}; seed ${used.seed ?? "?"}, lm_seed ${used.lm_seed ?? "?"}`)),
        el("button", { class: "quiet", onclick: () => downloadBlob(blob, name) }, "Download WAV"));
      addRecord({ family: "music", model: body.model, params: { ...params, seed: used.seed ?? params.seed, lm_seed: used.lm_seed ?? params.lm_seed },
        figures: [["", secs(wall * 1000)], ["", rtf]], output: { type: "audio", name, blob } });
    } catch (err) {
      made.replaceChildren(el("p", { class: err.message === "Cancelled." ? "empty" : "error" }, err.message));
    }
    job = null;
    go.disabled = false; cancel.hidden = true;
  });

  output.append(made);
  bar.append(style, go, cancel);
  settings.append(
    card("Lyrics", el("p", { class: "empty" }, "Sections in brackets: [Verse], [Chorus], [Bridge]…"), lyrics),
    card("Song", el("div", { class: "field" }, el("label", {}, "Score first"), cot.el),
      el("div", { class: "fields" }, field("Length, seconds at most", duration), field("Steps", steps)),
      el("div", { class: "fields" }, field("Seed", seed), field("Tokens seed", lmSeed))));

  filler = (p) => {
    style.value = p.style || ""; lyrics.value = p.lyrics || "";
    if (p.cot) cot.set(p.cot);
    duration.value = p.duration ?? ""; steps.value = p.steps || 32;
    seed.value = p.seed ?? ""; lmSeed.value = p.lm_seed ?? "";
  };
}

registerTab({ id: "music", family: "music", mount, fill: (p) => filler(p) });
