// The Avatar tab's logic that does not touch the page: cutting text into
// sentences as it streams, the emotion tags, the emotion nearest a
// sentence's embedding, and which face frame shows at a moment of the voice.
// The tab (tab-avatar.js) puts it on the page.

// Sentences cuts text that arrives in pieces into sentences, as soon as
// each one ends. A fenced code block is one piece of its own, marked code:
// shown, never spoken.
export class Sentences {
  constructor() { this.buf = ""; this.inCode = false; }

  // push adds text and returns the pieces it completed: {text, code}.
  push(text) {
    this.buf += text;
    const out = [];
    for (;;) {
      if (this.inCode) {
        const end = this.buf.indexOf("```");
        if (end < 0) break;
        out.push({ text: "```" + this.buf.slice(0, end + 3), code: true });
        this.buf = this.buf.slice(end + 3);
        this.inCode = false;
        continue;
      }
      const fence = this.buf.indexOf("```");
      const cut = sentenceEnd(fence < 0 ? this.buf : this.buf.slice(0, fence), this.final || fence >= 0);
      if (cut > 0) {
        const s = this.buf.slice(0, cut).trim();
        this.buf = this.buf.slice(cut);
        if (s) out.push({ text: s, code: false });
        continue;
      }
      if (fence >= 0) {
        const before = this.buf.slice(0, fence).trim();
        if (before) out.push({ text: before, code: false });
        this.buf = this.buf.slice(fence + 3);
        this.inCode = true;
        continue;
      }
      break;
    }
    return out;
  }

  // flush returns what is left once the text is complete.
  flush() {
    this.final = true;
    const out = this.push("");
    const rest = this.buf.trim();
    if (rest) out.push({ text: this.inCode ? "```" + rest : rest, code: this.inCode });
    this.buf = "";
    this.inCode = false;
    this.final = false;
    return out;
  }
}

// sentenceEnd is where the first sentence of s ends, 0 for none yet: after
// . ! ? … (and closing quotes or brackets) followed by a space, or at a line
// break. A stop inside a number (3.5) or after a lone initial does not end
// one. At the end of the text a stop ends it only when the text is final.
function sentenceEnd(s, final) {
  const re = /([.!?…]+["'”’)\]]*)(\s+|$)|\n+/g;
  let m;
  while ((m = re.exec(s))) {
    if (m[0].startsWith("\n")) {
      if (m.index === 0) continue;
      return m.index + m[0].length;
    }
    if (m[2] === "" && !final) return 0;
    const before = s.slice(0, m.index);
    if (m[1] === "." && /(^|\s)[A-Z]$/.test(before)) continue; // an initial
    if (m[1] === "." && /\b(Mr|Mrs|Ms|Dr|St|vs|etc|e\.g|i\.e)$/.test(before)) continue;
    return m.index + m[0].length;
  }
  return 0;
}

// maxTag is the most a tag can hold, brackets included: past it, an open
// bracket is ordinary text. As the server's.
const maxTag = 24;

// stripTags takes the tags out of a sentence: the first one that names an
// emotion (by name or label, any case) and the sentence without any tag.
export function stripTags(sentence, emotions) {
  let found = null;
  let out = "";
  let rest = sentence;
  for (;;) {
    const open = rest.indexOf("[");
    if (open < 0) break;
    const end = rest.indexOf("]", open);
    if (end < 0 || end - open + 1 > maxTag) {
      out += rest.slice(0, open + 1);
      rest = rest.slice(open + 1);
      continue;
    }
    out += rest.slice(0, open);
    const tag = rest.slice(open + 1, end).trim().toLowerCase();
    const e = emotions.find((x) => x.name === tag || (x.label && x.label === tag));
    if (e && !found) found = e.name;
    rest = rest.slice(end + 1).replace(/^ +/, "");
  }
  out += rest;
  return { emotion: found, text: out.split(/\s+/).filter(Boolean).join(" ") };
}

// The prefix nomic is asked with, on anchors and sentences alike, as the
// server's reader does.
export const EMBED_PREFIX = "search_query: ";

function unit(v) {
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n) || 1;
  return v.map((x) => x / n);
}

// centroids is each emotion's anchors averaged, given the anchors' vectors
// in the order of the emotions' anchors, flattened.
export function centroids(emotions, vectors) {
  const out = [];
  let i = 0;
  for (const e of emotions) {
    let c = null;
    for (let k = 0; k < e.anchors.length; k++, i++) {
      const v = unit(vectors[i]);
      if (!c) c = new Array(v.length).fill(0);
      for (let j = 0; j < v.length; j++) c[j] += v[j];
    }
    out.push({ name: e.name, centroid: c ? unit(c) : null });
  }
  return out;
}

// A sentence takes an emotion only if it is clearly one: its likeness to
// the emotion at least FLOOR, and MARGIN above its likeness to neutral.
// Measured with nomic v2 on the English anchors: narration ("He watched the
// boats.") sits at 0.33 to 0.40 on boredom, a plain feeling ("Sadly, it
// rained all week.") at 0.47 and above, with neutral 0.15 to 0.40 below.
const FLOOR = 0.45, MARGIN = 0.15;

// nearestEmotion is the emotion whose centroid is closest to vec, or
// neutral when none is clearly closer.
export function nearestEmotion(vec, cents) {
  const v = unit(vec);
  let best = null, top = -Infinity, neutral = -Infinity;
  for (const c of cents) {
    if (!c.centroid) continue;
    let dot = 0;
    for (let j = 0; j < v.length; j++) dot += v[j] * c.centroid[j];
    if (c.name === "neutral") neutral = dot;
    if (dot > top) { top = dot; best = c.name; }
  }
  if (best !== "neutral" && (top < FLOOR || top - neutral < MARGIN)) return "neutral";
  return best;
}

// Scheduler picks the frame to show at a moment of the audio clock. A
// frame of a line shows when the line's audio plays its time. A rest frame
// shows only while no line plays, and only if it was made before every line
// still to play: the server renders a line ahead of its sound, and the rest
// frames it makes after it belong after it.
export class Scheduler {
  constructor() { this.lines = new Map(); this.rests = []; this.shown = null; }

  // frame takes a frame as the server sent it: {line, at_ms, rest, seq}
  // and whatever the page attaches (its picture).
  frame(f) {
    if (f.rest) {
      this.rests.push(f);
      if (this.rests.length > 64) this.rests.shift();
      return;
    }
    const l = this.lines.get(f.line);
    if (!l) return; // a line dropped, or never begun
    if (l.first === Infinity) l.first = f.seq;
    l.frames.push(f); // the server sends a line's frames in order
  }

  // begin says line n starts playing at time start (seconds, the audio
  // clock); frames for it are kept from now on.
  begin(n, start) {
    if (!this.lines.has(n)) this.lines.set(n, { start, end: Infinity, frames: [], done: false, first: Infinity });
  }

  // extend says line n's audio scheduled so far ends at end.
  extend(n, end) { const l = this.lines.get(n); if (l) l.end = end; }

  // finish says line n has all its audio.
  finish(n) { const l = this.lines.get(n); if (l) l.done = true; }

  // drop forgets every line: on an interruption, nothing of them shows.
  drop() { this.lines.clear(); }

  // playing is the line whose audio plays at now, or null.
  playing(now) {
    for (const [n, l] of this.lines) if (now >= l.start && now < l.end) return n;
    return null;
  }

  // pick is the frame to show at now, or the one shown before when there is
  // none to replace it.
  pick(now) {
    let bound = Infinity;
    for (const [n, l] of this.lines) {
      if (l.done && now >= l.end) { this.lines.delete(n); continue; }
      if (now >= l.start && now < l.end) {
        const t = (now - l.start) * 1000;
        let i = -1;
        for (let k = 0; k < l.frames.length && l.frames[k].at_ms <= t; k++) i = k;
        if (i >= 0) {
          this.shown = l.frames[i];
          l.frames.splice(0, i); // the ones before it are past
        }
        // Frames late: the last one holds, never a rest frame.
        return this.shown;
      }
      bound = Math.min(bound, l.first);
    }
    let pick = -1;
    for (let k = 0; k < this.rests.length && this.rests[k].seq < bound; k++) pick = k;
    if (pick >= 0) {
      this.shown = this.rests[pick];
      this.rests.splice(0, pick + 1);
    }
    return this.shown;
  }
}

// THA3's rule for a picture, checked in the page before it is sent.
export const PICTURE_RULE = "512x512 pixels, a transparent background, the character upright and facing forward, the head inside the 128x128 box at the centre of the top half";

// checkPicture says what is wrong with a picture's pixels (RGBA bytes,
// width w, height h), or "" for nothing.
export function checkPicture(rgba, w, h) {
  if (w !== 512 || h !== 512) return `The picture is ${w}x${h}: it must be ${PICTURE_RULE}.`;
  let clear = 0;
  for (let i = 3; i < rgba.length; i += 4) if (rgba[i] === 0) clear++;
  if (clear < (w * h) / 20) return `The picture has no transparent background: it must be ${PICTURE_RULE}.`;
  return "";
}

// parseFrame reads a binary frame message: a 4-byte big-endian length, the
// JSON header, the JPEG.
export function parseFrame(buf) {
  const view = new DataView(buf);
  const n = view.getUint32(0);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  return { ...header, jpeg: new Uint8Array(buf, 4 + n) };
}
