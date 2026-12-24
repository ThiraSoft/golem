// Video: Wan 2.2 image to video. A start picture and a prompt in, an MP4
// out; the figures are the server's, total and a sampling step.
import { addRecord } from "./history.js";
import { registerTab, withModel, chosenModel, api, sse, downloadBlob, el, card, field, choiceGrid, empty, dropZone, base64Of, b64Blob, secs, loraCard } from "./studio.js";

const sizes = [
  { value: "832x480", label: "Landscape", sub: "832×480" }, { value: "480x832", label: "Portrait", sub: "480×832" },
  { value: "640x640", label: "Square", sub: "640²" }, { value: "1280x720", label: "HD", sub: "1280×720" },
  { value: "720x1280", label: "HD portrait", sub: "720×1280" },
];

// Wan's defaults (wan.DefaultFrames, DefaultFPS, DefaultSteps, DefaultCFG).
const DEFAULTS = { frames: 81, fps: 16, steps: 4, cfg: 1 };

// shownURL gives the URL of the output on show, the one before it given back.
let shown = null;
function shownURL(blob) {
  if (shown) URL.revokeObjectURL(shown);
  shown = URL.createObjectURL(blob);
  return shown;
}

let filler = () => {}, taker = () => {};
let busy = false;

function mount({ output, bar, settings }) {
  const start = dropZone({ kind: "image", label: "The start picture", hint: "The video begins on it. Choose one, drop one, or use a picture from the history." });
  const made = el("div", { class: "made" });
  const prompt = el("textarea", { id: "vid-prompt", rows: 1, placeholder: "What happens", "aria-label": "What happens" });
  const go = el("button", { class: "act" }, "Make");
  const progress = el("progress", { max: 1, value: 0, hidden: true });
  const negative = el("textarea", { id: "vid-negative", rows: 2, placeholder: "Wan's own when empty" });
  const size = choiceGrid(sizes, "832x480");
  const attention = choiceGrid([{ value: "int8", label: "8 bits", sub: "quicker" }, { value: "fp16", label: "FP16", sub: "ComfyUI's" }], "int8");
  const frames = el("input", { id: "vid-frames", type: "number", min: 5, max: 161, step: 4, value: DEFAULTS.frames });
  const fps = el("input", { id: "vid-fps", type: "number", min: 1, max: 60, value: DEFAULTS.fps });
  const steps = el("input", { id: "vid-steps", type: "number", min: 1, max: 50, value: DEFAULTS.steps });
  const cfg = el("input", { id: "vid-cfg", type: "number", min: 0, max: 20, step: 0.5, value: DEFAULTS.cfg });
  const seed = el("input", { id: "vid-seed", type: "number", min: 0, placeholder: "Random" });
  const length = el("p", { class: "empty" });
  const lora = loraCard({ pairs: true });
  const showLength = () => { length.textContent = `${(+frames.value / (+fps.value || 16)).toFixed(1)} s of video.`; };
  frames.addEventListener("input", showLength);
  fps.addEventListener("input", showLength);
  showLength();
  made.append(empty("No video yet", "Give a start picture and say what happens, then Make. Five seconds take about a minute and a half on an RX 9070 XT."));

  go.addEventListener("click", async () => {
    if (busy || !chosenModel("video")) return;
    const picture = start.get();
    if (!picture) { made.replaceChildren(el("p", { class: "error" }, "A start picture is needed.")); return; }
    if (!prompt.value.trim()) { prompt.focus(); return; }
    const params = { prompt: prompt.value.trim(), negative_prompt: negative.value.trim(), size: size.get(),
      frames: +frames.value || DEFAULTS.frames, fps: +fps.value || DEFAULTS.fps, steps: +steps.value || DEFAULTS.steps, cfg: +cfg.value,
      attn8: attention.get() === "int8" };
    if (seed.value !== "") params.seed = +seed.value;
    if (!params.negative_prompt) delete params.negative_prompt;
    if (lora.get().length) params.loras = lora.get();
    busy = true; go.disabled = true; progress.hidden = false; progress.value = 0;
    made.replaceChildren(el("p", { class: "stage-line" }, "Waiting for the model…"));
    const t0 = performance.now();
    try {
      const body = withModel("video", { ...params, image: await base64Of(picture), stream: true });
      const resp = await api("/v1/videos/generations", { body });
      let done = false;
      for await (const { event, data } of sse(resp)) {
        const d = JSON.parse(data);
        if (event === "video_generation.progress") {
          progress.max = d.steps || 1; progress.value = d.step;
          made.replaceChildren(el("p", { class: "stage-line" }, `${d.stage}${d.steps > 1 ? `, ${d.step} of ${d.steps}` : ""} · ${((performance.now() - t0) / 1000).toFixed(0)} s`));
        } else if (event === "error") {
          throw new Error(d.error.message);
        } else if (event === "video_generation.completed") {
          done = true;
          const blob = b64Blob(d.b64_mp4, "video/mp4");
          const tm = d.timings || {};
          const name = `golem-video-${d.seed}.mp4`;
          const total = tm.total_ms ? secs(tm.total_ms) : secs(performance.now() - t0);
          const figures = [["", total], ["a step", tm.step_ms ? secs(tm.step_ms) : "?"]];
          made.replaceChildren(
            el("video", { src: shownURL(blob), controls: true, loop: true, autoplay: true, muted: true, playsinline: true }),
            el("p", { class: "figure" }, total, el("small", {}, `${tm.step_ms ? `${secs(tm.step_ms)} a sampling step, ` : ""}${d.frames} frames at ${d.fps} a second, ${d.size}, seed ${d.seed}`)),
            el("button", { class: "quiet", onclick: () => downloadBlob(blob, name) }, "Download MP4"));
          addRecord({ family: "video", model: body.model, params: { ...params, seed: d.seed }, inputs: { image: picture },
            figures, output: { type: "video", name, blob } });
        }
      }
      if (!done) throw new Error("The answer ended before the video.");
    } catch (err) {
      made.replaceChildren(el("p", { class: "error" }, err.message));
    }
    busy = false; go.disabled = false; progress.hidden = true;
  });

  output.append(el("div", { class: "inputs" }, start.el), made);
  bar.append(progress, prompt, go);
  settings.append(
    card("Video", el("div", { class: "field" }, el("label", {}, "Size"), size.el),
      el("div", { class: "fields" }, field("Frames", frames), field("Frames a second", fps)), length,
      el("div", { class: "fields" }, field("Steps", steps), field("CFG", cfg)), field("Seed", seed)),
    card("Attention", el("p", { class: "empty" }, "In 8 bits a clip takes about 15 % less time on an RX 9070 XT, 1 to 3 % off a step of FP16's."), attention.el),
    lora.el, card("Negative prompt", negative));

  filler = (p, inputs) => {
    prompt.value = p.prompt || "";
    negative.value = p.negative_prompt || "";
    if (p.size) size.set(p.size);
    frames.value = p.frames || DEFAULTS.frames; fps.value = p.fps || DEFAULTS.fps;
    steps.value = p.steps || DEFAULTS.steps; cfg.value = p.cfg ?? DEFAULTS.cfg;
    seed.value = p.seed ?? "";
    attention.set(p.attn8 ? "int8" : "fp16");
    if (inputs.image) start.set(inputs.image);
    lora.set(p.loras || []);
    showLength();
  };
  taker = (kind, blob) => { if (kind === "image") start.set(blob); };
}

registerTab({ id: "video", family: "video", mount, fill: (p, i) => filler(p, i), takes: ["image"], take: (k, b) => taker(k, b) });
