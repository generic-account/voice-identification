import { FINALISTS } from "./acquire.mjs";
import { nextPair } from "./pairs.mjs";
import { GpClient } from "./gp-client.mjs";
import { clipsForPair, LISTENER_STRATEGY, prepareTrial, repeatPair } from "./gp-listener.mjs";
import { poolFromVoices, speakerId } from "./voices-model.mjs";
import { createExplorer } from "./explorer.mjs";
import {
  availableVoices, parseShortlist, renderPreferences, renderShortlist, shortlistLink, voiceName,
} from "./preferences.mjs";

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
let staticSite = null;
const emptySession = () => ({
  schema_version: 1, seed: crypto.randomUUID(), playlist: "mixed",
  votes: [], bookmarks: [], accent_exclusions: [],
});

function normalizeSession(saved) {
  if (saved?.schema_version !== 1 || typeof saved.seed !== "string" || !Array.isArray(saved.votes)) {
    return null;
  }
  return {
    schema_version: 1, seed: saved.seed,
    playlist: Object.hasOwn(labels, saved.playlist) ? saved.playlist : "mixed",
    votes: saved.votes, bookmarks: Array.isArray(saved.bookmarks) ? saved.bookmarks : [],
    accent_exclusions: Array.isArray(saved.accent_exclusions) ? saved.accent_exclusions : [],
  };
}

function loadSession() {
  try {
    const raw = localStorage.getItem(storageKey);
    if (raw) return normalizeSession(JSON.parse(raw)) ?? emptySession();
  } catch {
    storageUnavailable = true;
  }
  return emptySession();
}

const session = loadSession();
task.value = session.playlist;

function showStatus(message = "") {
  status.textContent = [message, storageUnavailable ? "Browser storage is unavailable." : ""]
    .filter(Boolean).join(" ");
}

// The local server keeps a backup copy.
function backup() {
  fetch("session", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(session),
  }).catch(() => {});
}

// Restore the server's copy when it holds more votes, e.g. after site data was cleared.
async function restoreBackup() {
  try {
    const response = await fetch("session", { cache: "no-store" });
    if (response.status !== 200) return;
    const saved = normalizeSession(await response.json());
    if (saved && saved.votes.length > session.votes.length) {
      Object.assign(session, saved);
      task.value = session.playlist;
    }
  } catch {
    // No backup is available; keep the browser's copy.
  }
}

function persist() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(session));
  } catch {
    storageUnavailable = true;
  }
  if (staticSite === false) backup();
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
  const available = availableVoices(clips, { accent_exclusions: [], playlist: "mixed" });
  session.bookmarks.forEach((bookmark, index) => {
    const item = document.createElement("li");
    const number = document.createElement("span");
    number.className = "rank-number";
    number.textContent = index + 1;
    const name = document.createElement("strong");
    name.textContent = voiceName(bookmark.voice);
    // Play the starred clip, or another clip of the same voice if that one is gone.
    const clip = clips.find(entry => entry.id === bookmark.id) ?? available.get(bookmark.voice);
    const button = document.createElement("button");
    button.textContent = "Play";
    button.setAttribute("aria-label", `Play ${name.textContent}`);
    button.disabled = !clip;
    if (clip) button.onclick = () => play(clip, button, button, "Play");
    const remove = document.createElement("button");
    remove.className = "link";
    remove.textContent = "Unstar";
    remove.setAttribute("aria-label", `Unstar ${name.textContent}`);
    remove.onclick = () => {
      stopPlayback();
      toggleStar(bookmark);
    };
    item.append(number, name, button, remove);
    list.append(item);
  });
}

const isStarred = voice => session.bookmarks.some(entry => entry.voice === voice);

function toggleStar(clip) {
  if (isStarred(clip.voice)) {
    session.bookmarks = session.bookmarks.filter(entry => entry.voice !== clip.voice);
  } else {
    session.bookmarks.push({
      id: clip.id, voice: clip.voice, task: clip.task, sentence: clip.sentence,
      timestamp: new Date().toISOString(),
    });
  }
  persist();
  renderBookmarks();
  if (pair) for (const side of ["a", "b"]) showStar(side);
  updatePreferences();
}

function showStar(side) {
  const button = document.querySelector(`[data-side="${side}"] .star`);
  const on = isStarred(pair[side].voice);
  button.textContent = on ? "★ Starred" : "☆ Star";
  button.setAttribute("aria-pressed", String(on));
  button.setAttribute("aria-label", `Star voice ${side.toUpperCase()}`);
}

let explorer = null;
let gp = null;
let pool = null;
let gpReady;
let modelRevision = 0;
let fittedRevision = -1;
let fitting;
let scores = null;
let ranked = [];
let pairRequest = 0;
let fallbackLogged = false;

function logFallback(reason) {
  if (fallbackLogged) return;
  fallbackLogged = true;
  console.warn("Using the coverage scheduler.", reason);
}

// Ranking scores color the voice explorer, scaled across the voices compared so far.
function updatePreferences() {
  ranked = renderPreferences(clips, features, session, play, scores);
  if (!explorer) return;
  const low = Math.min(...ranked.map(row => row.score));
  const high = Math.max(...ranked.map(row => row.score));
  explorer.setScores(new Map(ranked.map(row => [
    speakerId(row.voice), high - low > 1e-6 ? (row.score - low) / (high - low) : 0.5,
  ])));
}

async function loadExplorer() {
  const response = await fetch("explorer.json");
  if (!response.ok) throw new Error(`Explorer request failed (${response.status})`);
  const data = await response.json();
  if (data.schema_version !== 1) throw new Error("Invalid explorer data");
  explorer = createExplorer(data, { play, staticClips: staticSite ? clips : null });
  byId("explorer").hidden = false;
  return data;
}

async function startGp() {
  try {
    pool = poolFromVoices(await loadExplorer());
    if (pool.n < 2 || pool.index.size !== pool.n ||
        !pool.ids.every(id => typeof id === "string" && id) || !pool.pcs.every(Number.isFinite)) {
      throw new Error("Invalid explorer voice pool");
    }
    const { pcs, n, d } = pool;
    gp = new GpClient();
    const strategy = FINALISTS[LISTENER_STRATEGY] ?? LISTENER_STRATEGY;
    const rawInputs = strategy.model_options?.inputs === "pc10+raw"
      ? { raw: pool.raw, rawNames: pool.rawNames } : {};
    await gp.init({ pcs, n, d, ...rawInputs, strategy: LISTENER_STRATEGY });
  } catch (error) {
    gp?.close();
    gp = null;
    logFallback(error);
  }
}

async function chooseGpPair(trial, revision, isCurrent) {
  // A playlist or accent change needs a fresh mask, but can reuse the same fit.
  if (fittedRevision !== revision) {
    fittedRevision = revision;
    fitting = gp.comparisons(trial.comparisons, revision).then(() => gp.mean(revision));
  }
  const { result: mean } = await fitting;
  if (!isCurrent()) return null;
  scores = new Map(pool.ids.map((id, i) => [`clac:${id}`, mean[i]]));

  const rejected = [];
  const maxAttempts = 8;
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const { result } = await gp.nextPair(trial.seed, trial.history, revision, {
      blocked: trial.blocked, rejected, trial: trial.trial,
    });
    if (!isCurrent()) return null;
    if (!result) {
      logFallback("The GP returned no eligible voice pair.");
      return null;
    }
    const clips = clipsForPair(trial, result.pair);
    if (clips) return { ...result, clips };
    rejected.push(result.pair);
  }
  logFallback("The GP did not find a matched sentence within eight attempts.");
  return null;
}

async function renderPair(announcement = "") {
  const request = ++pairRequest;
  const revision = modelRevision;
  const isCurrent = () => request === pairRequest && revision === modelRevision;
  const started = performance.now();
  stopPlayback();
  const comparison = byId("comparison");
  pair = null;
  comparison.hidden = true;
  showStatus();
  const timer = setTimeout(() => {
    if (isCurrent()) showStatus("Choosing the next pair…");
  }, 300);
  let selection;
  let trial;
  try {
    await gpReady;
    if (!isCurrent()) return;
    if (gp) {
      trial = prepareTrial(clips, pool, session.votes, session.playlist, session.seed, session.accent_exclusions);
      // A refit at ~400 comparisons can take a few minutes on a slow phone. Past that, assume
      // the worker is stuck and fall back rather than wait forever.
      let timeout;
      const limit = new Promise((_, reject) => {
        timeout = setTimeout(() => reject(new Error("The GP worker did not answer within 5 minutes.")), 300000);
      });
      const repeat = repeatPair(clips, session.votes, trial.task, session.seed, session.accent_exclusions);
      try {
        selection = repeat ? { clips: repeat, rule: "repeat", via: `vote ${repeat.repeatOf + 1}` }
          : await Promise.race([chooseGpPair(trial, revision, isCurrent), limit]);
      } finally {
        clearTimeout(timeout);
      }
    }
  } catch (error) {
    if (!isCurrent()) return;
    gp?.close();
    gp = null;
    scores = null;
    logFallback(error);
  } finally {
    clearTimeout(timer);
  }
  if (!isCurrent()) return;
  const excluded = new Set(session.accent_exclusions.map(entry => entry.voice));
  const eligible = clips.filter(clip => !excluded.has(clip.voice));
  pair = selection?.clips ?? nextPair(eligible, session.votes, session.playlist, session.seed);
  comparison.hidden = !pair;
  if (pair) console.info("Listening pair", {
    trial: trial?.trial ?? session.votes.length,
    rule: selection?.rule ?? "coverage", via: selection?.via ?? "fallback",
    ms: Math.round(performance.now() - started),
  });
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
    card.querySelector(".star").onclick = () => toggleStar(clip);
    showStar(side);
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
    ...(Number.isInteger(pair.repeatOf) ? { repeat_of: pair.repeatOf } : {}),
  });
  modelRevision += 1;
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
  const link = shortlistLink(clips, session, ranked.length ? ranked : undefined);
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

// The whole saved session (votes, stars, hidden voices) as JSON, for offline analysis.
// Phones get the share sheet when it can carry files; elsewhere it downloads.
byId("download-votes").addEventListener("click", async () => {
  const note = byId("share-status");
  const name = `voice-votes-${new Date().toISOString().slice(0, 10)}.json`;
  const file = new File([JSON.stringify(session, null, 1)], name, { type: "application/json" });
  if (navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file] });
      return;
    } catch (error) {
      if (error.name === "AbortError") return;
    }
  }
  const url = URL.createObjectURL(file);
  const link = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  note.textContent = `${session.votes.length} votes saved.`;
});

// A shared link opens a listen-only view and leaves this browser's session alone.
const shared = parseShortlist(location.hash);
addEventListener("hashchange", () => location.reload());

try {
  const response = await fetch("catalog.json", { cache: "no-store" });
  if (!response.ok) throw new Error("Catalog request failed");
  const catalog = await response.json();
  if (catalog.schema_version !== 1 || !Array.isArray(catalog.clips)) throw new Error("Invalid catalog");
  staticSite = catalog.static === true;
  if (staticSite) navigator.storage?.persist?.().catch(() => {});
  clips = catalog.clips;
  features = catalog.features ?? {};
  if (shared) {
    byId("listening").hidden = true;
    byId("playlist-control").hidden = true;
    byId("shared").hidden = false;
    byId("shared-ranked").hidden = shared.ranked.length === 0;
    byId("shared-starred").hidden = shared.starred.length === 0;
    renderShortlist(clips, features, shared.ranked, play);
    renderShortlist(clips, features, shared.starred, play, "shared-starred-list");
  } else {
    gpReady = startGp();
    if (!staticSite) await restoreBackup();
    modelRevision += 1;
    task.disabled = false;
    persist();
    renderPair();
    renderBookmarks();
  }
} catch (error) {
  console.error(error);
  renderBookmarks();
  showStatus("Could not load the listening catalog. Check the local server and reload.");
}
