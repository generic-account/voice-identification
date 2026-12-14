// Only explicit A/B choices between available voices contribute to the displayed record.
function voiceRecords(votes, eligible) {
  const entries = new Map();
  const comparisons = [];
  for (const { a, b, answer } of votes) {
    if (answer !== "a" && answer !== "b") continue;
    if (a.voice === b.voice || !eligible.has(a.voice) || !eligible.has(b.voice)) continue;
    const [winner, loser] = answer === "a" ? [a.voice, b.voice] : [b.voice, a.voice];
    for (const voice of [winner, loser]) {
      if (!entries.has(voice)) entries.set(voice, { voice, wins: 0, losses: 0, score: 0 });
    }
    entries.get(winner).wins++;
    entries.get(loser).losses++;
    comparisons.push([entries.get(winner), entries.get(loser)]);
  }
  return { ranked: [...entries.values()], comparisons };
}

// A regularized Bradley–Terry fit.
export function rankVoices(votes, eligible) {
  const { ranked, comparisons } = voiceRecords(votes, eligible);
  const maxDegree = ranked.reduce((max, row) => Math.max(max, row.wins + row.losses), 1);
  const step = 1 / (1 + maxDegree / 2);
  for (let pass = 0; pass < 100; pass++) {
    const gradient = new Map(ranked.map(row => [row, -row.score]));
    for (const [winner, loser] of comparisons) {
      const change = 1 / (1 + Math.exp(winner.score - loser.score));
      gradient.set(winner, gradient.get(winner) + change);
      gradient.set(loser, gradient.get(loser) - change);
    }
    let movement = 0;
    for (const row of ranked) {
      const change = step * gradient.get(row);
      row.score += change;
      movement = Math.max(movement, Math.abs(change));
    }
    if (movement < 0.00001) break;
  }
  return assignRanks(ranked);
}

export function rankPosterior(votes, eligible, scores) {
  const { ranked } = voiceRecords(votes, eligible);
  return assignRanks(ranked.filter(row => scores.has(row.voice)).map(row => ({
    ...row, score: scores.get(row.voice),
  })));
}

function assignRanks(ranked) {
  ranked.sort((a, b) => b.score - a.score || a.voice.localeCompare(b.voice));
  let rank = 1;
  return ranked.map((row, index) => {
    if (index && ranked[index - 1].score - row.score > .0001) rank = index + 1;
    return { ...row, rank };
  });
}

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

export function voiceName(id) {
  const number = /^clac:spk(\d+)$/.exec(id)?.[1];
  return number ? `Voice ${number}` : id;
}

export function availableVoices(clips, session) {
  const excluded = new Set(session.accent_exclusions.map(entry => entry.voice));
  const available = new Map();
  for (const clip of clips) {
    if (excluded.has(clip.voice)) continue;
    const previous = available.get(clip.voice);
    const matchesFilter = session.playlist === "mixed" || clip.task === session.playlist;
    const previousMatches = session.playlist === "mixed" || previous?.task === session.playlist;
    if (!previous || (matchesFilter && !previousMatches) ||
        (matchesFilter === previousMatches && clip.duration > previous.duration)) {
      available.set(clip.voice, clip);
    }
  }
  return available;
}

const shortlistSize = 10;
const rankingListSize = 10;
const shortlistKey = "shortlist";
const starredKey = "starred";
const shortId = voice => encodeURIComponent(voice.replace(/^clac:/, ""));
const fullId = id => (id.includes(":") ? id : `clac:${id}`);

// Links carry voice IDs only, never votes. CLAC IDs drop their prefix to stay short.
export function shortlistLink(clips, session, ranked = rankVoices(session.votes, availableVoices(clips, session))) {
  const starred = session.bookmarks.map(bookmark => bookmark.voice);
  if (!ranked.length && !starred.length) return "";
  const parts = [`${shortlistKey}=${ranked.slice(0, shortlistSize).map(row => shortId(row.voice)).join(",")}`];
  if (starred.length) parts.push(`${starredKey}=${starred.map(shortId).join(",")}`);
  const url = new URL(location.href);
  url.hash = parts.join("&");
  return url.href;
}

export function parseShortlist(hash) {
  const params = new URLSearchParams(hash.replace(/^#/, ""));
  if (!params.has(shortlistKey)) return null;
  const ids = key => (params.get(key) ?? "").split(",").filter(Boolean).map(fullId);
  return { ranked: ids(shortlistKey), starred: ids(starredKey) };
}

export function renderShortlist(clips, features, voices, playClip, listId = "shortlist-list") {
  const available = availableVoices(clips, { accent_exclusions: [], playlist: "mixed" });
  const list = document.getElementById(listId);
  list.replaceChildren();
  voices.forEach((voice, index) => {
    const item = el("li");
    const values = features[voice];
    const detail = values ? `${values.median_pitch_hz} Hz · ${values.pitch_span_st} st` : "";
    const button = el("button", "Play");
    button.type = "button";
    button.setAttribute("aria-label", `Play ${voiceName(voice)}`);
    const clip = available.get(voice);
    if (clip) button.onclick = () => playClip(clip, button, button, "Play");
    else {
      button.disabled = true;
      button.title = "Not in this catalog";
    }
    item.append(el("span", String(index + 1), "rank-number"), el("strong", voiceName(voice)),
      el("span", detail, "record"), button);
    list.append(item);
  });
}

export function renderPreferences(clips, features, session, playClip, scores) {
  const available = availableVoices(clips, session);
  const ranked = scores ? rankPosterior(session.votes, available, scores) : rankVoices(session.votes, available);

  function replay(voice) {
    const button = el("button", "Play");
    button.type = "button";
    button.setAttribute("aria-label", `Play ${voiceName(voice)}`);
    button.onclick = () => playClip(available.get(voice), button, button, "Play");
    return button;
  }

  const starred = new Set(session.bookmarks.map(entry => entry.voice));

  function fill(id, rows) {
    const list = document.getElementById(id);
    list.replaceChildren(...rows.map(row => {
      const item = el("li");
      const record = el("span", `${row.wins}–${row.losses}`, "record");
      record.title = `${row.wins} ${row.wins === 1 ? "win" : "wins"}, ${row.losses} ${row.losses === 1 ? "loss" : "losses"}`;
      const name = el("strong", voiceName(row.voice));
      // Stars only mark voices here; they never change the ranking.
      if (starred.has(row.voice)) {
        const mark = el("span", " ★", "star-mark");
        mark.title = "Starred";
        mark.setAttribute("aria-label", "starred");
        name.append(mark);
      }
      item.append(el("span", String(row.rank), "rank-number"), name, record, replay(row.voice));
      return item;
    }));
  }

  // Mirror the top and bottom of the ranking. With few voices the two lists split them.
  const count = ranked.length;
  const highest = Math.min(rankingListSize, Math.ceil(count / 2));
  const lowest = Math.min(rankingListSize, Math.floor(count / 2));
  fill("ranking-high", ranked.slice(0, highest));
  fill("ranking-low", ranked.slice(count - lowest).reverse());
  document.getElementById("ranking-lists").hidden = count === 0;
  document.getElementById("empty-ranking").hidden = count > 0;
  document.getElementById("share-link").disabled = count === 0 && session.bookmarks.length === 0;

  return ranked;
}
