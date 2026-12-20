// Embeddings: two texts side by side, one request, the cosine of their
// vectors and the milliseconds a text.
import { addRecord } from "./history.js";
import { registerTab, withModel, chosenModel, api, downloadBlob, el, card, empty } from "./studio.js";

const A = "The cat sleeps on the warm windowsill.";
const B = "Un chat dort au soleil près de la fenêtre.";

let filler = () => {};

export function cosine(u, v) {
  let dot = 0, nu = 0, nv = 0;
  for (let i = 0; i < u.length; i++) { dot += u[i] * v[i]; nu += u[i] * u[i]; nv += v[i] * v[i]; }
  return nu && nv ? dot / Math.sqrt(nu * nv) : 0;
}

function mount({ output, bar, settings }) {
  const a = el("textarea", { id: "emb-a", rows: 5, "aria-label": "First text" });
  const b = el("textarea", { id: "emb-b", rows: 5, "aria-label": "Second text" });
  a.value = A; b.value = B;
  const result = el("div", { class: "made" }, empty("Two texts, one number", "Compare them: the closer their meanings, the nearer the cosine is to 1."));
  const go = el("button", { class: "act" }, "Compare");
  let busy = false;

  go.addEventListener("click", async () => {
    if (busy || !chosenModel("embed")) return;
    const texts = [a.value.trim(), b.value.trim()];
    if (!texts[0] || !texts[1]) return;
    busy = true; go.disabled = true;
    result.replaceChildren(el("p", { class: "stage-line" }, "Waiting for the model…"));
    try {
      const body = withModel("embed", { input: texts });
      const t0 = performance.now();
      const ans = await (await api("/v1/embeddings", { body })).json();
      const ms = performance.now() - t0;
      const vecs = ans.data.sort((x, y) => x.index - y.index).map((d) => d.embedding);
      const cos = cosine(vecs[0], vecs[1]);
      const each = `${(ms / 2).toFixed(1)} ms a text`;
      const json = JSON.stringify({ model: body.model, input: texts, cosine: cos, embeddings: vecs });
      const name = `golem-embeddings-${Date.now()}.json`;
      result.replaceChildren(
        el("p", { class: "figure big" }, cos.toFixed(4), el("small", {}, "cosine")),
        el("p", { class: "figure" }, each, el("small", {}, `${ms.toFixed(1)} ms for both, measured by this page (the first request also loads the model); ${vecs[0].length} dimensions`)),
        el("button", { class: "quiet", onclick: () => downloadBlob(new Blob([json], { type: "application/json" }), name) }, "Download JSON"));
      addRecord({ family: "embed", model: body.model, params: { a: texts[0], b: texts[1] },
        figures: [["cosine", cos.toFixed(4)], ["", each]], output: { type: "json", name, text: json } });
    } catch (err) {
      result.replaceChildren(el("p", { class: "error" }, err.message));
    }
    busy = false; go.disabled = false;
  });

  output.append(el("div", { class: "pair" }, a, b), result);
  bar.append(el("p", { class: "bar-note" }, "Write two texts above, in any language."), go);
  settings.append(card("About", el("p", { class: "empty" },
    "Both texts go in one request; the time a text is the request's over two. nomic runs on the processor.")));
  filler = (p) => { a.value = p.a || ""; b.value = p.b || ""; };
}

registerTab({ id: "embed", family: "embed", mount, fill: (p) => filler(p) });
