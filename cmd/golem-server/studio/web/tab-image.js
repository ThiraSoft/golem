import { registerTab, withModel, chosenModel, api, sse, downloadBlob, el } from "./studio.js";

// The comparison: Krea 2's two speeds by its three precisions, one seed.
const speeds = [["normal", "Normal"], ["ramp", "Ramp"]];
const precisions = [["fp16", "FP16"], ["fp8_dynamic", "FP8 dynamic"], ["fp8_native", "FP8 native"]];

// draw one picture, streamed; onStep(step, steps) while it runs. Resolves
// to { blob, seed, timings }.
async function drawOne(req, onStep) {
  // Krea 2 by name: the shelf's choice may change while the grid runs.
  const resp = await api("/v1/images/generations", { body: { ...req, model: "krea2", stream: true } });
  for await (const { event, data } of sse(resp)) {
    const d = JSON.parse(data);
    if (event === "image_generation.progress") onStep(d.step, d.steps);
    else if (event === "error") throw new Error(d.error.message);
    else if (event === "image_generation.completed") {
      const png = Uint8Array.from(atob(d.b64_json), (c) => c.charCodeAt(0));
      return { blob: new Blob([png], { type: "image/png" }), seed: d.seed, timings: d.timings || {} };
    }
  }
  throw new Error("the answer ended before the picture");
}

const secs = (ms) => `${(ms / 1000).toFixed(2)} s`;

// The pictures on show, as object URLs, given back before the next ones.
let shown = [];
function show(blob) {
  const url = URL.createObjectURL(blob);
  shown.push(url);
  return url;
}
function forget() {
  for (const url of shown) URL.revokeObjectURL(url);
  shown = [];
}

const sizes = ["768x1024", "1024x768", "1024x1024", "832x1216", "512x512"];

function field(label, input) {
  return el("div", {}, el("label", { for: input.id }, label), input);
}

function mount(work) {
  const prompt = el("textarea", { id: "img-prompt", rows: 3, placeholder: "A red fox in the snow, photo" });
  const size = el("select", { id: "img-size" }, sizes.map((s) => el("option", { value: s }, s.replace("x", " × "))));
  const steps = el("input", { id: "img-steps", type: "number", min: 1, max: 50, value: 8 });
  const seed = el("input", { id: "img-seed", type: "number", min: 0, placeholder: "Random" });
  const speed = el("select", { id: "img-speed" }, el("option", { value: "normal" }, "Normal"), el("option", { value: "ramp" }, "Ramp, about a third faster"));
  const precision = el("select", { id: "img-precision" },
    el("option", { value: "fp16" }, "FP16"), el("option", { value: "fp8_dynamic" }, "FP8 dynamic"), el("option", { value: "fp8_native" }, "FP8 native"));
  const kreaOnly = el("div", { class: "row" }, field("Speed", speed), field("Precision", precision));
  const draw = el("button", { class: "act" }, "Draw");
  const compare = el("button", { class: "quiet", title: "The same prompt and seed at both speeds and the three precisions: six pictures, about a minute" }, "Compare speeds and precisions");
  const bar = el("progress", { max: 1, value: 0, hidden: true });
  const out = el("div", { class: "picture" });

  const isKrea = () => { const e = chosenModel("image"); return e && e.id === "krea2"; };
  const refresh = () => { kreaOnly.hidden = !isKrea(); compare.hidden = !isKrea(); };

  draw.addEventListener("click", async () => {
    if (!prompt.value.trim() || !chosenModel("image")) return;
    const req = { prompt: prompt.value.trim(), size: size.value, steps: +steps.value || 8, stream: true };
    if (seed.value !== "") req.seed = +seed.value;
    if (isKrea()) { req.speed = speed.value; req.precision = precision.value; }
    draw.disabled = compare.disabled = true; bar.hidden = false; bar.value = 0;
    forget();
    out.replaceChildren(el("p", { class: "empty" }, "Waiting for the model…"));
    const start = performance.now();
    let firstStep = 0;
    try {
      const resp = await api("/v1/images/generations", { body: withModel("image", req) });
      for await (const { event, data } of sse(resp)) {
        const d = JSON.parse(data);
        if (event === "image_generation.progress") {
          if (!firstStep) firstStep = performance.now();
          bar.max = d.steps; bar.value = d.step;
          out.replaceChildren(el("p", { class: "empty" }, `Step ${d.step} of ${d.steps}`));
        } else if (event === "image_generation.completed") {
          const end = performance.now();
          const png = Uint8Array.from(atob(d.b64_json), (c) => c.charCodeAt(0));
          const blob = new Blob([png], { type: "image/png" });
          const params = { ...req, seed: d.seed };
          delete params.stream;
          const tm = d.timings || {};
          const load = tm.load_ms ? `, ${secs(tm.load_ms)} reading the model` : "";
          out.replaceChildren(
            el("img", { src: show(blob), alt: req.prompt }),
            el("div", {},
              el("p", { class: "figure" }, tm.sample_ms ? `${secs(tm.sample_ms)} sampling` : `${((end - start) / 1000).toFixed(1)} s`,
                el("small", {}, `${((end - start) / 1000).toFixed(1)} s in all${load}, seed ${d.seed}`)),
              el("div", { class: "row" },
                el("button", { class: "quiet", onclick: () => downloadBlob(blob, `golem-${d.seed}.png`) }, "Download PNG"),
                el("button", { class: "quiet", onclick: () => navigator.clipboard.writeText(JSON.stringify(params, null, 2)) }, "Copy parameters"))));
        } else if (event === "error") {
          throw new Error(d.error.message);
        }
      }
    } catch (err) {
      out.replaceChildren(el("p", { class: "error" }, err.message));
    }
    draw.disabled = compare.disabled = false; bar.hidden = true;
  });

  compare.addEventListener("click", async () => {
    if (!prompt.value.trim() || !isKrea()) return;
    const base = { prompt: prompt.value.trim(), size: size.value, steps: +steps.value || 8 };
    base.seed = seed.value !== "" ? +seed.value : Math.floor(Math.random() * 2 ** 31);
    seed.value = base.seed;
    draw.disabled = compare.disabled = true;
    forget();
    const cells = {};
    const grid = el("div", { class: "compare" },
      el("div", {}), precisions.map(([, label]) => el("div", { class: "head" }, label)),
      speeds.map(([s, slabel]) => [el("div", { class: "head side" }, slabel), precisions.map(([p]) => {
        const c = el("figure", {}, el("div", { class: "empty" }, "Waiting"));
        cells[`${s}/${p}`] = c;
        return c;
      })]));
    out.replaceChildren(grid, el("p", { class: "empty" },
      `Seed ${base.seed}. Normal FP16 is the picture ComfyUI draws for this seed; the ramp draws another composition, about a third sooner. Times are the sampling alone.`));
    for (const [s] of speeds) {
      for (const [p] of precisions) {
        const c = cells[`${s}/${p}`];
        try {
          const r = await drawOne({ ...base, speed: s, precision: p }, (step, n) => c.replaceChildren(el("div", { class: "empty" }, `Step ${step} of ${n}`)));
          const url = show(r.blob);
          c.replaceChildren(
            el("a", { href: url, download: `golem-${base.seed}-${s}-${p}.png`, title: "Download this picture" }, el("img", { src: url, alt: `${s}, ${p}` })),
            el("figcaption", {}, el("span", { class: "figure" }, r.timings.sample_ms ? secs(r.timings.sample_ms) : "")));
        } catch (err) {
          c.replaceChildren(el("div", { class: "error" }, err.message));
        }
      }
    }
    draw.disabled = compare.disabled = false;
  });

  work.append(
    el("div", { class: "row" }, el("div", { class: "wide" }, el("label", { for: "img-prompt" }, "What to draw"), prompt)),
    el("div", { class: "row" }, field("Size", size), field("Steps", steps), field("Seed", seed)),
    kreaOnly, el("div", { class: "row" }, draw, compare), bar, out);
  refresh();
  refreshChosen = refresh;
}

// One listener for the page's life: the shelf's choice of model shows or
// hides Krea 2's settings in whichever mount is current.
let refreshChosen = () => {};
document.addEventListener("change", (ev) => { if (ev.target.name === "model") setTimeout(() => refreshChosen()); });

registerTab({ id: "image", family: "image", mount });
