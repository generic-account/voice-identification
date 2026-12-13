// A regularized Bradley–Terry fit. Only explicit A/B choices are comparisons.
export function rankVoices(votes, eligible) {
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
  const ranked = [...entries.values()];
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

function voiceName(id) {
  const number = /^clac:spk(\d+)$/.exec(id)?.[1];
  return number ? `Voice ${number}` : id;
}

function axis(values, unit) {
  const lower = Math.min(...values);
  const upper = Math.max(...values);
  const step = Math.max(unit, Math.ceil((upper - lower) / (3 * unit)) * unit);
  const min = Math.max(0, Math.floor((lower - step * .15) / step) * step);
  const max = Math.max(min + step * 2, Math.ceil((upper + step * .15) / step) * step);
  const ticks = [];
  for (let tick = min; tick <= max; tick += step) ticks.push(tick);
  return { ticks, percent: value => 100 * (value - min) / (max - min) };
}

function availableVoices(clips, session) {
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

export function preferenceSummary(clips, features, session) {
  const ranked = rankVoices(session.votes, availableVoices(clips, session));
  if (!ranked.length) return "";
  const lines = [
    "My voice preferences",
    "",
    "Shortlist from my A/B listening choices.",
    "Source: MIT's Crowdsourced Language Assessment Corpus (CLAC), Haulcy & Glass, 2021.",
    "https://sls.csail.mit.edu/downloads/clac/",
    "",
  ];
  for (const row of ranked.slice(0, 10)) {
    const values = features[row.voice];
    const pitch = values
      ? ` — median pitch ${values.median_pitch_hz} Hz, pitch span ${values.pitch_span_st} semitones` : "";
    lines.push(`${row.rank}. ${voiceName(row.voice)} (${row.voice}) — ${row.wins} wins, ${row.losses} losses${pitch}`);
  }
  lines.push("", "Pitch measurements are from the full Grandfather reading.");
  return lines.join("\n") + "\n";
}

export function renderPreferences(clips, features, session, playClip) {
  const available = availableVoices(clips, session);
  const ranked = rankVoices(session.votes, available);
  const saved = new Set(session.bookmarks.map(clip => clip.voice));
  const favored = new Set(ranked.filter(row => row.wins > row.losses).map(row => row.voice));

  function replay(voice) {
    const button = el("button", "Play");
    button.type = "button";
    button.setAttribute("aria-label", `Play ${voiceName(voice)}`);
    button.onclick = () => playClip(available.get(voice), button, button, "Play");
    return button;
  }

  const list = document.getElementById("ranking-list");
  list.replaceChildren();
  document.getElementById("empty-ranking").hidden = ranked.length > 0;
  document.getElementById("share-summary").disabled = ranked.length === 0;
  ranked.forEach(row => {
    const item = el("li");
    const number = el("span", String(row.rank), "rank-number");
    const info = el("div");
    info.append(el("strong", voiceName(row.voice) + (saved.has(row.voice) ? " ★" : "")));
    info.append(el("small", `${row.wins} ${row.wins === 1 ? "win" : "wins"} · ${row.losses} ${row.losses === 1 ? "loss" : "losses"}`));
    item.append(number, info, replay(row.voice));
    list.append(item);
  });

  const map = document.getElementById("pitch-map");
  const previouslySelected = map.querySelector('[aria-pressed="true"]')?.dataset.voice;
  map.replaceChildren();
  const points = Object.entries(features).filter(([voice, values]) => available.has(voice) &&
    Number.isFinite(values.median_pitch_hz) && Number.isFinite(values.pitch_span_st));
  if (!points.length) {
    map.append(el("p", "Pitch measurements aren’t available for this catalog yet.", "panel-note"));
    return;
  }

  const x = axis(points.map(([, values]) => values.median_pitch_hz), 10);
  const y = axis(points.map(([, values]) => values.pitch_span_st), 1);
  const chart = el("div", undefined, "pitch-chart");
  chart.setAttribute("role", "group");
  chart.setAttribute("aria-label", "Voice pitch scatter plot");
  const plot = el("div", undefined, "plot");
  const detail = el("div", undefined, "plot-detail");
  const legend = el("div", undefined, "chart-key");
  legend.append(el("span", "More wins than losses", "key-favored"));
  if (saved.size) legend.append(el("span", "Bookmarked", "key-bookmarked"));
  function tick(value, isX) {
    const mark = el("span", String(value), isX ? "tick x-tick" : "tick y-tick");
    const position = (isX ? x : y).percent(value);
    mark.style[isX ? "left" : "bottom"] = `${position}%`;
    mark.setAttribute("aria-hidden", "true");
    plot.append(mark);
  }
  x.ticks.forEach(value => tick(value, true));
  y.ticks.forEach(value => tick(value, false));
  const buttons = new Map();
  function select(voice, values) {
    for (const [id, button] of buttons) button.setAttribute("aria-pressed", String(id === voice));
    const description = el("div");
    description.append(el("strong", voiceName(voice)));
    description.append(el("small", `${values.median_pitch_hz} Hz median · ${values.pitch_span_st} semitones span`));
    detail.replaceChildren(description, replay(voice));
  }
  for (const [voice, values] of points) {
    const dot = el("button", undefined, "plot-dot");
    dot.type = "button";
    dot.dataset.voice = voice;
    dot.classList.toggle("favored", favored.has(voice));
    dot.classList.toggle("bookmarked", saved.has(voice));
    dot.style.left = `${x.percent(values.median_pitch_hz)}%`;
    dot.style.bottom = `${y.percent(values.pitch_span_st)}%`;
    dot.setAttribute("aria-pressed", "false");
    dot.title = `${voiceName(voice)}: ${values.median_pitch_hz} Hz, ${values.pitch_span_st} semitones`;
    dot.setAttribute("aria-label", dot.title);
    dot.onclick = () => select(voice, values);
    buttons.set(voice, dot);
    plot.append(dot);
  }
  chart.append(el("span", "Pitch span (semitones)", "y-label"), plot,
    el("span", "Median pitch (Hz)", "x-label"));
  map.append(chart, legend, detail);
  const initial = points.find(([voice]) => voice === previouslySelected)
    ?? points.find(([voice]) => voice === ranked[0]?.voice) ?? points[0];
  select(...initial);
}
