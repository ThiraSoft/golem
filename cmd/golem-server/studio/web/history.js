// The studio's history: the last outputs, kept in this browser (IndexedDB),
// with what made them. Nothing of it is on the server.
//
// A record: { id, family, model, time, params, inputs: {name: Blob},
// figures: [[label, text]], output: { type, name, blob?, text? } }, type one
// of image, video, audio, text, json, chat.

export const LIMIT = 50;
const DB = "golem-studio", STORE = "outputs";

let db = null;
let broken = false;
const watchers = [];

function open() {
  if (db) return Promise.resolve(db);
  return new Promise((ok, fail) => {
    let req;
    try { req = indexedDB.open(DB, 1); } catch (err) { fail(err); return; }
    req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: "id", autoIncrement: true });
    req.onsuccess = () => { db = req.result; ok(db); };
    req.onerror = () => fail(req.error);
  }).catch((err) => { broken = true; throw err; });
}

// tx runs fn on the store and resolves with what fn's last request gave.
async function tx(mode, fn) {
  const d = await open();
  return new Promise((ok, fail) => {
    const t = d.transaction(STORE, mode);
    const out = fn(t.objectStore(STORE));
    t.oncomplete = () => ok(out && out.result);
    t.onerror = () => fail(t.error);
    t.onabort = () => fail(t.error || new Error("history write aborted"));
  });
}

function changed() { for (const fn of watchers) fn(); }

// trim drops the oldest records past LIMIT.
async function trim() {
  const keys = await tx("readonly", (s) => s.getAllKeys());
  if (keys.length <= LIMIT) return;
  const drop = keys.slice(0, keys.length - LIMIT); // keys grow with time
  await tx("readwrite", (s) => { for (const k of drop) s.delete(k); });
}

// addRecord keeps rec and returns its id; null when there is no history.
export async function addRecord(rec) {
  try {
    const r = { ...rec, time: rec.time || Date.now() };
    delete r.id;
    const id = await tx("readwrite", (s) => s.add(r));
    await trim();
    changed();
    return id;
  } catch {
    changed();
    return null;
  }
}

// putRecord replaces record id and moves it to the top: a chat conversation
// that goes on. It returns the record's new id.
export async function putRecord(id, rec) {
  if (id != null) {
    try { await tx("readwrite", (s) => s.delete(id)); } catch {}
  }
  return addRecord({ ...rec, time: Date.now() });
}

// listRecords gives every record, the newest first.
export async function listRecords() {
  try {
    const all = await tx("readonly", (s) => s.getAll());
    return (all || []).sort((a, b) => b.id - a.id);
  } catch {
    return [];
  }
}

// deleteRecord forgets one record.
export async function deleteRecord(id) {
  try { await tx("readwrite", (s) => s.delete(id)); } catch {}
  changed();
}

// clearRecords forgets every record, or those of one family.
export async function clearRecords(family) {
  try {
    if (!family) {
      await tx("readwrite", (s) => s.clear());
    } else {
      const ids = (await listRecords()).filter((r) => r.family === family).map((r) => r.id);
      await tx("readwrite", (s) => { for (const id of ids) s.delete(id); });
    }
  } catch {}
  changed();
}

export function onHistory(fn) { watchers.push(fn); }

// historyAvailable is false once the browser refused the database.
export function historyAvailable() { return !broken; }

// Ask the browser not to purge the history when it runs short of space.
if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});
