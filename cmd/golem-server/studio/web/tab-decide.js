// Decisions: a state and typed questions in, every option's probability
// out, through /v1/systemone (Jev's shape). Laya answers, or a chat model
// weighing each option; the model card lists both.
import { addRecord } from "./history.js";
import { registerTab, withModel, chosenModel, api, downloadBlob, el, card, field, empty } from "./studio.js";

const STATE = { subject: "Refund not received", body: "I returned the jacket three weeks ago and I still have not been refunded. This is the second time I write." };
const QUESTIONS = {
  department: { type: "choice", instructions: "Which team should handle this email?", criteria: { billing: "payments, refunds", support: "technical problems", sales: "new orders" } },
  urgency: { type: "score", instructions: "How urgent is this email?", criteria: ["not urgent", "somewhat urgent", "urgent", "critical"] },
  spam: { type: "noul", instructions: "This email is spam." },
};

let filler = () => {};

const pct = (p) => `${(p * 100).toFixed(1)} %`;

function bars(rows, pick) {
  return el("div", { class: "bars" }, rows.map(([label, p]) =>
    el("div", { class: `bar-row${label === pick ? " pick" : ""}` },
      el("span", { class: "bar-label" }, label),
      el("span", { class: "bar-track" }, el("span", { class: "bar-fill", style: `width: ${Math.max(0, Math.min(1, p)) * 100}%` })),
      el("span", { class: "bar-value" }, pct(p)))));
}

// answerView draws one answer of Jev's shape.
function answerView(id, a) {
  const head = el("div", { class: "answer-head" }, el("strong", {}, id));
  let body;
  if (a.type === "noul") {
    head.append(el("span", {}, ` yes ${pct(a.noul)}`));
    body = bars([["yes", a.noul], ["no", 1 - a.noul]], a.noul >= 0.5 ? "yes" : "no");
  } else {
    const rows = Object.entries(a.probabilities || {});
    const pick = a.type === "choice" ? a.choice : (a.legend || {})[String(Math.round(a.score))];
    const shown = a.type === "score" ? rows.map(([k, p]) => [(a.legend || {})[k] || k, p]) : rows;
    head.append(el("span", {}, a.type === "choice" ? ` ${a.choice}` : ` score ${a.score}`),
      a.confidence !== undefined ? el("small", {}, ` confidence ${pct(a.confidence)}`) : null);
    body = bars(shown, pick);
  }
  return el("div", { class: "answer" }, head, body,
    a.rl_agent ? el("small", { class: "empty" }, `act probability ${pct(a.rl_agent.act_probability)}`) : null);
}

function mount({ output, bar, settings }) {
  const state = el("textarea", { id: "dec-state", rows: 6, spellcheck: false, "aria-label": "State" });
  const questions = el("textarea", { id: "dec-questions", rows: 12, spellcheck: false, "aria-label": "Questions" });
  const system = el("textarea", { id: "dec-system", rows: 3, placeholder: "Optional, read by a chat model only" });
  state.value = JSON.stringify(STATE, null, 2);
  questions.value = JSON.stringify(QUESTIONS, null, 2);
  const result = el("div", { class: "decided" }, empty("Probabilities, not a guess", "Edit the state and the questions, then Decide: every option comes back with its probability."));
  const go = el("button", { class: "act" }, "Decide");
  const systemCard = card("System turn", el("p", { class: "empty" }, "A chat model reads it before the state; Laya has no use for it."), system);
  const isChat = () => { const e = chosenModel("decide"); return e && e.family === "chat"; };
  const refresh = () => { systemCard.hidden = !isChat(); };
  let busy = false;

  go.addEventListener("click", async () => {
    if (busy || !chosenModel("decide")) return;
    let s, q;
    try { s = JSON.parse(state.value); } catch (err) { result.replaceChildren(el("p", { class: "error" }, `The state is not JSON: ${err.message}`)); return; }
    try { q = JSON.parse(questions.value); } catch (err) { result.replaceChildren(el("p", { class: "error" }, `The questions are not JSON: ${err.message}`)); return; }
    const req = { state: s, questions: q };
    if (isChat() && system.value.trim()) req.system = system.value.trim();
    busy = true; go.disabled = true;
    result.replaceChildren(el("p", { class: "stage-line" }, "Waiting for the model…"));
    try {
      const body = withModel("decide", req);
      const t0 = performance.now();
      const resp = await fetch("/v1/systemone", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const ms = performance.now() - t0;
      const ans = await resp.json().catch(() => ({}));
      // Jev's refusals are {"detail": "…"}; the router's are OpenAI's.
      if (!resp.ok) throw new Error(ans.detail || (ans.error && ans.error.message) || `${resp.status} ${resp.statusText}`);
      const name = `golem-decision-${Date.now()}.json`;
      const json = JSON.stringify({ request: body, answer: ans }, null, 2);
      result.replaceChildren(
        el("p", { class: "figure" }, `${ms.toFixed(1)} ms`, el("small", {}, `measured by this page (the first request also loads the model); ${ans.usage ? ans.usage.input_tokens : "?"} tokens read`)),
        ...Object.entries(ans.answers || {}).map(([id, a]) => answerView(id, a)),
        el("button", { class: "quiet", onclick: () => downloadBlob(new Blob([json], { type: "application/json" }), name) }, "Download JSON"));
      addRecord({ family: "decide", model: body.model, params: { state: state.value, questions: questions.value, system: req.system || "" },
        figures: [["", `${ms.toFixed(1)} ms`], ["", `${Object.keys(ans.answers || {}).length} answers`]], output: { type: "json", name, text: json } });
    } catch (err) {
      result.replaceChildren(el("p", { class: "error" }, err.message));
    }
    busy = false; go.disabled = false;
  });

  output.append(el("div", { class: "decide-in" }, field("State", state), field("Questions", questions)), result);
  bar.append(el("p", { class: "bar-note" }, "A state and its questions, in Jev's JSON."), go);
  settings.append(systemCard, card("Question types", el("p", { class: "empty" },
    "choice: one of its criteria, an object of option and meaning. score: a level of its criteria, a list from low to high. noul: yes or no. Each takes instructions.")));
  refresh();
  refreshChosen = refresh;
  filler = (p) => { state.value = p.state || ""; questions.value = p.questions || ""; system.value = p.system || ""; refresh(); };
}

let refreshChosen = () => {};
document.addEventListener("change", (ev) => { if (ev.target.name === "model") setTimeout(() => refreshChosen()); });

registerTab({ id: "decide", family: "decide", mount, fill: (p) => filler(p) });
