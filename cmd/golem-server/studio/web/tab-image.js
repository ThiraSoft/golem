import { addRecord } from "./history.js";
import { registerTab, withModel, chosenModel, api, sse, downloadBlob, el, card, field, choiceGrid, empty, loraCard } from "./studio.js";

// The comparison: Krea 2's two speeds by its three precisions, one seed.
const speeds = [["normal", "Normal"], ["ramp", "Ramp"]];
const precisions = [["fp16", "FP16"], ["fp8_dynamic", "FP8 dynamic"], ["fp8_native", "FP8 native"]];

// The sampling time of each cell against normal FP16, measured on an RX 9070
// XT at 768 × 1024, eight steps (7.19 s): what the grid's buttons say.
const relative = {
  "normal/fp16": "0 %", "normal/fp8_dynamic": "−10 %", "normal/fp8_native": "−26 %",
  "ramp/fp16": "−33 %", "ramp/fp8_dynamic": "−37 %", "ramp/fp8_native": "−46 %",
};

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

const sizes = [
  { value: "768x1024", label: "Portrait", sub: "768×1024" }, { value: "1024x768", label: "Landscape", sub: "1024×768" },
  { value: "1024x1024", label: "Square", sub: "1024²" }, { value: "832x1216", label: "Tall", sub: "832×1216" },
  { value: "1216x832", label: "Wide", sub: "1216×832" }, { value: "512x512", label: "Small", sub: "512²" },
];

function mount({ output, bar: barSlot, settings }) {
  const prompt = el("textarea", { id: "img-prompt", rows: 1, placeholder: "Describe what to draw: a red fox in the snow, photo", "aria-label": "What to draw" });
  const sizeGrid = choiceGrid(sizes, "768x1024");
  const size = { get value() { return sizeGrid.get(); }, set value(v) { sizeGrid.set(v); } };
  const steps = el("input", { id: "img-steps", type: "number", min: 1, max: 50, value: 8 });
  const seed = el("input", { id: "img-seed", type: "number", min: 0, placeholder: "Random" });
  // Krea 2's speed and precision, one grid: speeds down, precisions across.
  const speed = { value: "normal" }, precision = { value: "fp16" };
  const cellsOf = [];
  const pick = (s, p) => {
    speed.value = s; precision.value = p;
    for (const b of cellsOf) b.setAttribute("aria-pressed", String(b.dataset.s === s && b.dataset.p === p));
  };
  const speedGrid = el("div", { class: "speed-grid" }, el("span", {}),
    speeds.map(([, l]) => el("span", { class: "head" }, l)),
    precisions.map(([p, pl]) => [el("span", { class: "head side" }, pl), speeds.map(([s]) => {
      const b = el("button", { type: "button", class: "choice", "data-s": s, "data-p": p, onclick: () => pick(s, p), title: `${s}, ${p}` }, relative[`${s}/${p}`]);
      cellsOf.push(b);
      return b;
    })]));
  pick("normal", "fp16");
  const kreaOnly = el("div", {}, el("p", { class: "empty" }, "Sampling time against normal FP16, on an RX 9070 XT at 768 × 1024. Ramp draws another composition; FP8 trades a little fidelity."), speedGrid);
  const draw = el("button", { class: "act" }, "Draw");
  const compare = el("button", { class: "quiet", title: "The same prompt and seed at both speeds and the three precisions: six pictures, about a minute" }, "Compare speeds and precisions");
  const bar = el("progress", { max: 1, value: 0, hidden: true });
  const out = el("div", { class: "picture" }, empty("No picture yet", "Describe it in the bar below, then Draw."));

  const isKrea = () => { const e = chosenModel("image"); return e && e.id === "krea2"; };
  const refresh = () => { kreaCard.hidden = !isKrea(); lora.el.hidden = !isKrea(); };

  draw.addEventListener("click", async () => {
    if (!prompt.value.trim() || !chosenModel("image")) return;
    const req = { prompt: prompt.value.trim(), size: size.value, steps: +steps.value || 8, stream: true };
    if (seed.value !== "") req.seed = +seed.value;
    if (isKrea()) {
      req.speed = speed.value; req.precision = precision.value;
      const l = lora.get();
      if (l.length) req.loras = l;
    }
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
          addRecord({ family: "image", model: chosenModel("image").id, params,
            figures: [["", tm.sample_ms ? `${secs(tm.sample_ms)} sampling` : `${((end - start) / 1000).toFixed(1)} s`]],
            output: { type: "image", name: `golem-${d.seed}.png`, blob } });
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
    if (lora.get().length) base.loras = lora.get();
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
          addRecord({ family: "image", model: "krea2", params: { ...base, speed: s, precision: p },
            figures: [["", r.timings.sample_ms ? `${secs(r.timings.sample_ms)} sampling` : ""]],
            output: { type: "image", name: `golem-${base.seed}-${s}-${p}.png`, blob: r.blob } });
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

  output.append(out);
  barSlot.append(bar, prompt, draw);
  prompt.addEventListener("keydown", (ev) => { if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); draw.click(); } });
  const kreaCard = card("Speed and precision", kreaOnly, compare);
  const lora = loraCard();
  settings.append(card("Picture", el("div", { class: "field" }, el("label", {}, "Size"), sizeGrid.el), el("div", { class: "fields" }, field("Steps", steps), field("Seed", seed))), kreaCard, lora.el);
  refresh();
  refreshChosen = refresh;
  filler = (params) => {
    prompt.value = params.prompt || "";
    if (params.size) size.value = params.size;
    if (params.steps) steps.value = params.steps;
    seed.value = params.seed ?? "";
    pick(params.speed || "normal", params.precision || "fp16");
    lora.set(params.loras || []);
    refresh();
  };
}

let filler = () => {};

// One listener for the page's life: the shelf's choice of model shows or
// hides Krea 2's settings in whichever mount is current.
let refreshChosen = () => {};
document.addEventListener("change", (ev) => { if (ev.target.name === "model") setTimeout(() => refreshChosen()); });

registerTab({ id: "image", family: "image", mount, fill: (params) => filler(params), takes: [] });
