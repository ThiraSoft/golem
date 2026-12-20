// Talking head: InfiniteTalk. A picture and a voice in, an MP4 as long as
// the voice out, the voice in it. Figures: total and a sampling step,
// measured by the server.
import { addRecord } from "./history.js";
import { registerTab, withModel, chosenModel, api, sse, downloadBlob, el, card, field, choiceGrid, empty, dropZone, base64Of, b64Blob, secs } from "./studio.js";
import { decode24k, toInt16, wavBlob } from "./audio.js";

const sizes = [
  { value: "640x640", label: "Square", sub: "640²" }, { value: "832x480", label: "Landscape", sub: "832×480" },
  { value: "480x832", label: "Portrait", sub: "480×832" }, { value: "1280x720", label: "HD", sub: "1280×720" },
];

// InfiniteTalk's defaults, as GET /v1/videos/talk gives them
// (wan.DefaultTalkSteps, DefaultTalkWindow, DefaultTalkMotion).
const DEFAULTS = { steps: 4, window: 81, motion: 9, audio_scale: 1 };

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
  const face = dropZone({ kind: "image", label: "The face", hint: "A picture of who speaks: a file, or one from the history." });
  const voice = dropZone({ kind: "audio", label: "The voice", hint: "A recording (WAV, MP3, …), or speech or a song from the history." });
  const made = el("div", { class: "made" }, empty("No video yet", "Give a face and a voice, then Make. The video lasts as long as the voice."));
  const prompt = el("textarea", { id: "talk-prompt", rows: 1, placeholder: "Optional: a woman speaks warmly to the camera", "aria-label": "What the video shows" });
  const go = el("button", { class: "act" }, "Make");
  const progress = el("progress", { max: 1, value: 0, hidden: true });
  const negative = el("textarea", { id: "talk-negative", rows: 2, placeholder: "InfiniteTalk's own when empty" });
  const size = choiceGrid(sizes, "640x640");
  const steps = el("input", { id: "talk-steps", type: "number", min: 1, max: 50, value: DEFAULTS.steps });
  const seed = el("input", { id: "talk-seed", type: "number", min: 0, placeholder: "Random" });
  const scale = el("input", { id: "talk-scale", type: "number", min: 0, max: 4, step: 0.1, value: DEFAULTS.audio_scale });
  const win = el("input", { id: "talk-window", type: "number", min: 17, max: 161, step: 4, value: DEFAULTS.window });
  const motion = el("input", { id: "talk-motion", type: "number", min: 1, max: 33, step: 4, value: DEFAULTS.motion });
  const length = el("p", { class: "empty" });
  voice.onchange = async (b) => {
    length.textContent = "";
    if (!b) return;
    try { length.textContent = `${((await decode24k(b)).length / 24000).toFixed(1)} s of voice, as long a video.`; }
    catch { length.textContent = "This recording cannot be read here."; }
  };

  go.addEventListener("click", async () => {
    if (busy || !chosenModel("talk")) return;
    const picture = face.get(), sound = voice.get();
    if (!picture || !sound) { made.replaceChildren(el("p", { class: "error" }, "A face and a voice are needed.")); return; }
    const params = { prompt: prompt.value.trim(), negative_prompt: negative.value.trim(), size: size.get(),
      steps: +steps.value || DEFAULTS.steps, audio_scale: +scale.value, window: +win.value || DEFAULTS.window, motion: +motion.value || DEFAULTS.motion };
    if (seed.value !== "") params.seed = +seed.value;
    for (const k of ["prompt", "negative_prompt"]) if (!params[k]) delete params[k];
    busy = true; go.disabled = true; progress.hidden = false; progress.value = 0;
    made.replaceChildren(el("p", { class: "stage-line" }, "Reading the voice…"));
    const t0 = performance.now();
    try {
      // Whatever the recording, the route gets a WAV.
      const wav = wavBlob([toInt16(await decode24k(sound))]);
      const body = withModel("talk", { ...params, image: await base64Of(picture), audio: await base64Of(wav), stream: true });
      made.replaceChildren(el("p", { class: "stage-line" }, "Waiting for the model…"));
      const resp = await api("/v1/videos/talk", { body });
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
          const name = `golem-talk-${d.seed}.mp4`;
          const total = tm.total_ms ? secs(tm.total_ms) : secs(performance.now() - t0);
          made.replaceChildren(
            el("video", { src: shownURL(blob), controls: true, playsinline: true }),
            el("p", { class: "figure" }, total, el("small", {}, `${tm.step_ms ? `${secs(tm.step_ms)} a sampling step, ` : ""}${(d.frames / d.fps).toFixed(1)} s of video, ${d.size}, seed ${d.seed}`)),
            el("button", { class: "quiet", onclick: () => downloadBlob(blob, name) }, "Download MP4"));
          addRecord({ family: "talk", model: body.model, params: { ...params, seed: d.seed }, inputs: { image: picture, audio: sound },
            figures: [["", total], ["a step", tm.step_ms ? secs(tm.step_ms) : "?"]], output: { type: "video", name, blob } });
        }
      }
      if (!done) throw new Error("The answer ended before the video.");
    } catch (err) {
      made.replaceChildren(el("p", { class: "error" }, err.message));
    }
    busy = false; go.disabled = false; progress.hidden = true;
  });

  output.append(el("div", { class: "inputs" }, face.el, voice.el), length, made);
  bar.append(progress, prompt, go);
  settings.append(
    card("Video", el("div", { class: "field" }, el("label", {}, "Size"), size.el),
      el("div", { class: "fields" }, field("Steps", steps), field("Seed", seed)),
      field("Voice strength", scale)),
    card("Windows", el("p", { class: "empty" }, "The video is made a window of frames at a time, each going on from the last frames of the one before."),
      el("div", { class: "fields" }, field("Frames a window", win), field("Frames carried over", motion))),
    card("Negative prompt", negative));

  filler = (p, inputs) => {
    prompt.value = p.prompt || ""; negative.value = p.negative_prompt || "";
    if (p.size) size.set(p.size);
    steps.value = p.steps || DEFAULTS.steps; seed.value = p.seed ?? "";
    scale.value = p.audio_scale ?? DEFAULTS.audio_scale; win.value = p.window || DEFAULTS.window; motion.value = p.motion || DEFAULTS.motion;
    if (inputs.image) face.set(inputs.image);
    if (inputs.audio) voice.set(inputs.audio);
  };
  taker = (kind, blob) => { if (kind === "image") face.set(blob); else if (kind === "audio") voice.set(blob); };
}

registerTab({ id: "talk", family: "talk", mount, fill: (p, i) => filler(p, i), takes: ["image", "audio"], take: (k, b) => taker(k, b) });
