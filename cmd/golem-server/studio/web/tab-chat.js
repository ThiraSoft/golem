import { putRecord } from "./history.js";
import { registerTab, withModel, chosenModel, api, sse, downloadBlob, el, card, field, empty } from "./studio.js";

const messages = [];
let busy = false;
let pending = null; // the picture of a turn taken back, sent with its retry
let recordId = null; // the conversation's record in the history
let redraw = () => {};

function mount({ output, bar, settings }) {
  const log = el("div", { class: "chat" });
  const text = el("textarea", { id: "chat-text", rows: 1, placeholder: "Ask something. Enter sends, Shift+Enter starts a new line.", "aria-label": "Your message" });
  const picture = el("input", { type: "file", accept: "image/*", id: "chat-picture" });
  const pictureRow = field("A picture to look at", picture);
  const send = el("button", { class: "act" }, "Send");
  const figures = el("p", { class: "empty figures" });
  // Not while an answer streams: the conversation it belongs to would be
  // saved empty.
  const fresh = el("button", { class: "quiet", onclick: () => { if (busy) return; messages.length = 0; recordId = null; draw(); figures.textContent = ""; } }, "New conversation");
  const actions = el("div", { class: "row" },
    el("button", { class: "quiet", onclick: saveMarkdown }, "Download as Markdown"), fresh);

  const sees = () => { const e = chosenModel("chat"); return e && e.args.includes("-mmproj"); };
  const draw = () => {
    if (!messages.length) { log.replaceChildren(empty("No conversation yet", "Write in the bar below, then Send.")); pictureRow.hidden = !sees(); return; }
    log.replaceChildren(...messages.map((m) => el("div", { class: `msg ${m.role}` },
      m.reasoning ? el("details", {}, el("summary", {}, "Reasoning"), el("p", {}, m.reasoning)) : null,
      m.image ? el("img", { src: m.image, alt: "The picture sent" }) : null,
      el("p", {}, m.text || (m.role === "assistant" && busy ? "…" : "")))));
    pictureRow.hidden = !sees();
    fresh.disabled = busy;
    output.scrollTop = output.scrollHeight;
  };

  async function go() {
    const prompt = text.value.trim();
    if (!prompt || busy || !chosenModel("chat")) return;
    const file = sees() && picture.files[0];
    const image = file ? await new Promise((ok) => { const r = new FileReader(); r.onload = () => ok(r.result); r.readAsDataURL(file); })
      : sees() ? pending : null;
    pending = null;
    messages.push({ role: "user", text: prompt, image });
    const answer = { role: "assistant", text: "", reasoning: "" };
    messages.push(answer);
    text.value = ""; picture.value = "";
    busy = true; send.disabled = true; draw();
    const body = withModel("chat", {
      stream: true, stream_options: { include_usage: true },
      messages: messages.slice(0, -1).map((m) => ({
        role: m.role,
        content: m.image ? [{ type: "text", text: m.text }, { type: "image_url", image_url: { url: m.image } }] : m.text,
      })),
    });
    const start = performance.now();
    let first = 0, tokens = 0;
    try {
      const resp = await api("/v1/chat/completions", { body });
      let ended = false;
      for await (const { data } of sse(resp)) {
        if (data === "[DONE]") { ended = true; break; }
        const chunk = JSON.parse(data);
        // The server reports what fails after the answer began (a prompt
        // longer than the context) as an event of the stream.
        if (chunk.error) throw new Error(chunk.error.message);
        if (chunk.usage) tokens = chunk.usage.completion_tokens;
        const d = chunk.choices && chunk.choices[0] && chunk.choices[0].delta;
        if (!d) continue;
        if ((d.content || d.reasoning_content) && !first) first = performance.now();
        answer.text += d.content || "";
        answer.reasoning += d.reasoning_content || "";
        draw();
      }
      if (!ended) throw new Error("The answer stopped before its end: the model may have stopped.");
      const end = performance.now();
      const rate = tokens > 1 && end > first ? (tokens - 1) / ((end - first) / 1000) : 0;
      const said = rate ? `${rate.toFixed(1)} tokens a second` : `${tokens} tokens`;
      const firstAfter = `${((first - start) / 1000).toFixed(2)} s`;
      recordId = await putRecord(recordId, {
        family: "chat", model: body.model,
        params: { messages: messages.map((m) => ({ role: m.role, text: m.text, image: m.image || null, reasoning: m.reasoning || "" })) },
        figures: [["", said], ["first token", firstAfter]],
        output: { type: "chat", name: "conversation.md", text: markdown() },
      });
      figures.replaceChildren(
        el("span", { class: "figure" }, said),
        ` First token after ${((first - start) / 1000).toFixed(2)} s, model loading and prompt included; measured by this page.`);
    } catch (err) {
      // A turn that got no answer is taken back, so that the next one does
      // not send it again; its text returns to the box.
      if (!answer.text) {
        messages.splice(-2, 2);
        text.value = prompt;
        pending = image;
      }
      figures.replaceChildren(el("span", { class: "error" }, err.message));
    }
    busy = false; send.disabled = false; draw();
  }

  send.addEventListener("click", go);
  text.addEventListener("keydown", (ev) => { if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); go(); } });
  output.append(log, figures);
  bar.append(text, send);
  settings.append(card("Conversation", pictureRow, actions));
  redraw = () => { figures.textContent = ""; draw(); };
  draw();
}

const markdown = () => messages.map((m) => `**${m.role === "user" ? "You" : "golem"}**\n\n${m.text}\n`).join("\n");

function saveMarkdown() {
  downloadBlob(new Blob([markdown()], { type: "text/markdown" }), "conversation.md");
}

// fill brings a conversation back from the history, to go on with it; it
// stays the same record.
function fill(params, inputs, rec) {
  if (busy) return;
  messages.splice(0, messages.length, ...(params.messages || []).map((m) => ({ ...m })));
  recordId = rec ? rec.id : null;
  redraw();
}

registerTab({ id: "chat", family: "chat", mount, fill });
