import { nextPair } from "./pairs.mjs";
import { createExplorer } from "./explorer.mjs";
import { parseShortlist, renderPreferences, renderShortlist, shortlistLink } from "./preferences.mjs";

const storageKey = "voice-reference-us-female-session-v1";
const byId = (id) => document.getElementById(id);
const task = byId("task");
const status = byId("status");
const labels = { grandfather: "Grandfather", rainbow: "Rainbow" };
let clips = [];
let features = {};
let pair = null;
let playback = null;
let storageUnavailable = false;
const emptySession = () => ({
  schema_version: 1, seed: crypto.randomUUID(), playlist: "mixed",
  votes: [], bookmarks: [], accent_exclusions: [],
});

function loadSession() {
  try {
    const raw = localStorage.getItem(storageKey);
    if (!raw) return emptySession();
    const saved = JSON.parse(raw);
    if (saved.schema_version === 1 && typeof saved.seed === "string" &&
        Array.isArray(saved.votes) && Array.isArray(saved.bookmarks)) {
      return {
        schema_version: saved.schema_version, seed: saved.seed,
        playlist: Object.hasOwn(labels, saved.playlist) ? saved.playlist : "mixed",
        votes: saved.votes, bookmarks: saved.bookmarks,
        accent_exclusions: Array.isArray(saved.accent_exclusions) ? saved.accent_exclusions : [],
      };
    }
  } catch {
    storageUnavailable = true;
  }
  return emptySession();
}

const session = loadSession();
task.value = session.playlist;

function showStatus(message = "") {
  status.textContent = [message, storageUnavailable ? "Browser storage is unavailable. Export to keep this session." : ""]
    .filter(Boolean).join(" ");
}

function persist() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(session));
  } catch {
    storageUnavailable = true;
  }
}

function stopPlayback() {
  if (!playback) return;
  playback.audio.pause();
  playback.label.textContent = playback.idleLabel;
  playback.button.setAttribute("aria-pressed", "false");
  playback = null;
}

function play(clip, button, label, idleLabel, progress) {
  if (playback?.button === button) {
    stopPlayback();
    return;
  }
  stopPlayback();
  showStatus();
  const audio = new Audio(clip.url);
  const current = { audio, button, label, idleLabel };
  playback = current;
  if (progress) progress.value = 0;
  label.textContent = "Stop";
  button.setAttribute("aria-pressed", "true");
  audio.addEventListener("timeupdate", () => {
    if (playback === current && progress) progress.value = audio.currentTime;
  });
  audio.addEventListener("ended", () => {
    if (playback !== current) return;
    if (progress) progress.value = progress.max;
    stopPlayback();
  });
  audio.play().catch(() => {
    if (playback !== current) return;
    stopPlayback();
    showStatus("This clip could not be played. Try replaying it or skip the pair.");
  });
}

function renderBookmarks() {
  const list = byId("bookmark-list");
  list.replaceChildren();
  byId("bookmarks").hidden = session.bookmarks.length === 0;
  byId("bookmark-count").textContent = session.bookmarks.length || "";
  for (const bookmark of session.bookmarks) {
    const item = document.createElement("li");
    const description = document.createElement("span");
    const controls = document.createElement("div");
    const title = `${labels[bookmark.task]} · sentence ${bookmark.sentence}`;
    description.textContent = title;
    const button = document.createElement("button");
    button.textContent = "Play saved clip";
    button.setAttribute("aria-label", `Play saved clip from ${title}`);
    button.disabled = !clips.some(clip => clip.id === bookmark.id);
    button.onclick = () => play(bookmark, button, button, "Play saved clip");
    const remove = document.createElement("button");
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", `Remove bookmark from ${title}`);
    remove.onclick = () => {
      stopPlayback();
      session.bookmarks = session.bookmarks.filter(entry => entry.voice !== bookmark.voice);
      persist();
      renderBookmarks();
      updatePreferences();
    };
    controls.append(button, remove);
    item.append(description, controls);
    list.append(item);
  }
}

let explorer = null;

// Ranking scores color the voice explorer, scaled across the voices compared so far.
function updatePreferences() {
  const ranked = renderPreferences(clips, features, session, play);
  if (!explorer) return;
  const low = Math.min(...ranked.map(row => row.score));
  const high = Math.max(...ranked.map(row => row.score));
  explorer.setScores(new Map(ranked.map(row => [
    row.voice.replace(/^clac:/, ""), high - low > 1e-6 ? (row.score - low) / (high - low) : 0.5,
  ])));
}

async function loadExplorer() {
  try {
    const response = await fetch("explorer.json");
    if (!response.ok) return;
    const data = await response.json();
    if (data.schema_version !== 1) return;
    byId("explorer").hidden = false;
    explorer = createExplorer(data, { play });
    updatePreferences();
  } catch (error) {
    console.error(error);
  }
}

function renderPair(announcement = "") {
  stopPlayback();
  const comparison = byId("comparison");
  const excluded = new Set(session.accent_exclusions.map(entry => entry.voice));
  const eligible = clips.filter(clip => !excluded.has(clip.voice));
  pair = nextPair(eligible, session.votes, session.playlist, session.seed);
  comparison.hidden = !pair;
  const inPlaylist = entry => session.playlist === "mixed" || entry.task === session.playlist;
  const voices = new Set(eligible.filter(inPlaylist).map(clip => clip.voice)).size;
  const comparisons = session.votes.filter(inPlaylist).length;
  byId("progress").textContent = `${voices} female ${voices === 1 ? "voice" : "voices"} · ${comparisons} ${comparisons === 1 ? "comparison" : "comparisons"} recorded`;
  const restore = byId("restore-accents");
  restore.hidden = excluded.size === 0;
  restore.textContent = `Restore ${excluded.size} hidden ${excluded.size === 1 ? "voice" : "voices"}`;
  updatePreferences();
  if (!pair) {
    showStatus(voices < 2 ? "This reading needs two eligible voices with a matching sentence."
      : "You’ve reached the end of the available pairs for this reading.");
    if (announcement) (excluded.size ? restore : task).focus();
    return;
  }

  byId("passage").textContent = `${labels[pair.a.task]} Passage`;
  byId("prompt").textContent = pair.a.text;
  for (const side of ["a", "b"]) {
    const card = document.querySelector(`[data-side="${side}"]`);
    const clip = pair[side];
    const progress = card.querySelector("progress");
    progress.max = clip.duration;
    progress.value = 0;
    card.querySelector(".duration").textContent = `${clip.duration.toFixed(1)}s`;
    const button = card.querySelector(".play");
    const label = card.querySelector(".play-text");
    const idle = `Play ${side.toUpperCase()}`;
    label.textContent = idle;
    button.setAttribute("aria-pressed", "false");
    button.onclick = () => play(clip, button, label, idle, progress);
    card.querySelector(".accent").onclick = () => {
      session.accent_exclusions.push({ voice: clip.voice, clip: clip.id, timestamp: new Date().toISOString() });
      persist();
      renderPair("Voice hidden for accent.");
    };
  }
  showStatus(announcement);
  if (announcement) document.querySelector('[data-side="a"] .play').focus();
}

function vote(answer) {
  if (!pair) return;
  session.votes.push({
    timestamp: new Date().toISOString(), task: pair.a.task, script: pair.a.script,
    sentence: pair.a.sentence, answer,
    a: { clip: pair.a.id, voice: pair.a.voice },
    b: { clip: pair.b.id, voice: pair.b.voice },
  });
  persist();
  renderPair("Next pair ready.");
}

for (const button of document.querySelectorAll("[data-answer]")) {
  button.addEventListener("click", () => vote(button.dataset.answer));
}

task.addEventListener("change", () => {
  session.playlist = task.value;
  persist();
  renderPair();
});

byId("restore-accents").addEventListener("click", () => {
  session.accent_exclusions = [];
  persist();
  renderPair("Hidden voices restored.");
});

byId("share-link").addEventListener("click", async () => {
  const link = shortlistLink(clips, session);
  if (!link) return;
  const field = byId("share-url");
  const note = byId("share-status");
  field.value = link;
  try {
    await navigator.clipboard.writeText(link);
    field.hidden = true;
    note.textContent = "Link copied.";
  } catch {
    field.hidden = false;
    field.select();
    note.textContent = "Copy this link.";
  }
});

// A shared link opens a listen-only view and leaves this browser's session alone.
const shared = parseShortlist(location.hash);
addEventListener("hashchange", () => location.reload());

try {
  const response = await fetch("catalog.json", { cache: "no-store" });
  if (!response.ok) throw new Error("Catalog request failed");
  const catalog = await response.json();
  if (catalog.schema_version !== 1 || !Array.isArray(catalog.clips)) throw new Error("Invalid catalog");
  clips = catalog.clips;
  features = catalog.features ?? {};
  if (shared) {
    byId("listening").hidden = true;
    byId("playlist-control").hidden = true;
    byId("shared").hidden = false;
    renderShortlist(clips, features, shared, play);
  } else {
    task.disabled = false;
    persist();
    renderPair();
    renderBookmarks();
    loadExplorer();
  }
} catch (error) {
  console.error(error);
  renderBookmarks();
  showStatus("Could not load the listening catalog. Check the local server and reload.");
}
