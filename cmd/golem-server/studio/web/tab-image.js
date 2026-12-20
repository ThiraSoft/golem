import { registerTab, withModel, chosenModel, api, sse, downloadBlob, el } from "./studio.js";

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
  const bar = el("progress", { max: 1, value: 0, hidden: true });
  const out = el("div", { class: "picture" });

  const isKrea = () => { const e = chosenModel("image"); return e && e.id === "krea2"; };
  const refresh = () => { kreaOnly.hidden = !isKrea(); };

  draw.addEventListener("click", async () => {
    if (!prompt.value.trim() || !chosenModel("image")) return;
    const req = { prompt: prompt.value.trim(), size: size.value, steps: +steps.value || 8, stream: true };
    if (seed.value !== "") req.seed = +seed.value;
    if (isKrea()) { req.speed = speed.value; req.precision = precision.value; }
    draw.disabled = true; bar.hidden = false; bar.value = 0;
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
          const drawing = firstStep ? (end - firstStep) / 1000 : 0;
          out.replaceChildren(
            el("img", { src: URL.createObjectURL(blob), alt: req.prompt }),
            el("div", {},
              el("p", { class: "figure" }, `${((end - start) / 1000).toFixed(1)} s`,
                el("small", {}, `${(drawing / Math.max(1, req.steps - 1)).toFixed(2)} s a step, seed ${d.seed}, model loading included in the total`)),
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
    draw.disabled = false; bar.hidden = true;
  });

  work.append(
    el("div", { class: "row" }, el("div", { class: "wide" }, el("label", { for: "img-prompt" }, "What to draw"), prompt)),
    el("div", { class: "row" }, field("Size", size), field("Steps", steps), field("Seed", seed)),
    kreaOnly, el("div", { class: "row" }, draw), bar, out);
  refresh();
  document.addEventListener("change", (ev) => { if (ev.target.name === "model") setTimeout(refresh); });
}

registerTab({ id: "image", family: "image", mount });
