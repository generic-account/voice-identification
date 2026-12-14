// Browse every study voice under any pair of axes (PCA projections, raw measurements or
// speaker-embedding components), listen to it, and find its nearest neighbors on those axes
// or over a whole group of axes.
import { groupRows, nearest, neighborChoices, visibleAxes } from "./neighbors.mjs";
import { createScatter } from "./scatter.mjs";

const viewKey = "voice-explorer-view-v1";
const neighborCount = 8;
const defaults = {
  x: "F0semitoneFrom27.5Hz_sma3nz_percentile50.0", y: "F2frequency_sma3nz_amean", passage: "grandfather",
  near: visibleAxes,
};
const passageNames = { grandfather: "Grandfather", rainbow: "Rainbow" };

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function voiceName(id) {
  const number = /spk(\d+)$/.exec(id)?.[1];
  return number ? `Voice ${number}` : id;
}

function loadView(axes, choices) {
  try {
    const saved = JSON.parse(localStorage.getItem(viewKey) ?? "{}");
    const valid = id => axes.has(id);
    return {
      x: valid(saved.x) ? saved.x : defaults.x,
      y: valid(saved.y) ? saved.y : defaults.y,
      passage: passageNames[saved.passage] ? saved.passage : defaults.passage,
      near: choices.has(saved.near) ? saved.near : defaults.near,
      selected: typeof saved.selected === "string" ? saved.selected : null,
    };
  } catch {
    return { ...defaults, selected: null };
  }
}

export function createExplorer(data, { play, staticClips = null }) {
  const axes = new Map(data.axes.map((axis, index) => [axis.id, { ...axis, index }]));
  const voices = new Map(data.voices.map(voice => [voice.id, voice]));
  const staticPreviews = new Map();
  for (const clip of staticClips ?? []) {
    const key = `${clip.voice}/${clip.task}`;
    const voice = voices.get(clip.voice.replace(/^clac:/, ""));
    if (!staticPreviews.has(key) || clip.sentence === voice?.clips[clip.task]?.sentence) {
      staticPreviews.set(key, clip);
    }
  }
  const choices = new Map(neighborChoices(data.axes).map(choice => [choice.value, choice]));
  const state = loadView(axes, choices);
  let scores = new Map();

  const xSelect = document.getElementById("axis-x");
  const ySelect = document.getElementById("axis-y");
  const passageSelect = document.getElementById("axis-passage");
  const nearSelect = document.getElementById("near-by");
  const detail = document.getElementById("voice-detail");
  for (const choice of choices.values()) {
    const option = el("option", choice.label);
    option.value = choice.value;
    nearSelect.append(option);
  }
  for (const select of [xSelect, ySelect]) {
    const groups = new Map();
    for (const axis of axes.values()) {
      if (!groups.has(axis.group)) {
        const group = el("optgroup");
        group.label = axis.group;
        groups.set(axis.group, group);
        select.append(group);
      }
      const option = el("option", axis.label);
      option.value = axis.id;
      groups.get(axis.group).append(option);
    }
  }
  const scatter = createScatter(document.getElementById("voice-map"), { onSelect: id => choose(id) });

  function save() {
    try {
      localStorage.setItem(viewKey, JSON.stringify(state));
    } catch {
      // The view still works without saving.
    }
  }

  function clipFor(voice) {
    if (staticClips) return staticPreviews.get(`clac:${voice.id}/${state.passage}`);
    const clip = voice.clips[state.passage];
    return clip && { url: `audio/${state.passage}/${voice.id}.wav?start=${clip.start}&end=${clip.end}` };
  }

  function playButton(voice, label = "Play", clip = clipFor(voice)) {
    const button = el("button", label);
    button.type = "button";
    button.setAttribute("aria-label", `${label} ${voiceName(voice.id)}`);
    button.disabled = !clip;
    button.onclick = () => play(clip, button, button, label);
    return button;
  }

  function currentPoints() {
    const x = axes.get(state.x).index;
    const y = axes.get(state.y).index;
    const points = [];
    for (const voice of voices.values()) {
      const values = voice.values[state.passage];
      if (!values || values[x] === null || values[y] === null) continue;
      points.push({ id: voice.id, x: values[x], y: values[y], score: scores.get(voice.id) ?? null });
    }
    return points;
  }

  // On the visible axes, distance scales each axis by its spread across the plotted voices.
  // Over a group, it is plain Euclidean distance on all of the group's values.
  function neighbors(points, id) {
    const choice = choices.get(state.near);
    if (!choice.indices) {
      const rows = points.map(point => ({ id: point.id, coords: [point.x, point.y] }));
      return nearest(rows, id, neighborCount, { standardize: true });
    }
    return nearest(groupRows(voices.values(), state.passage, choice.indices), id, neighborCount);
  }

  function renderDetail(points) {
    detail.replaceChildren();
    const voice = voices.get(state.selected);
    if (!voice || !points.some(point => point.id === voice.id)) {
      scatter.select(null);
      const message = !voice ? "Select a voice on the chart."
        : !voice.values[state.passage] ? `${voiceName(voice.id)} has no accepted ${passageNames[state.passage]} reading.`
          : `${voiceName(voice.id)} has no value on these axes.`;
      detail.append(el("p", message, "panel-note"));
      return;
    }
    const near = neighbors(points, voice.id);
    scatter.select(voice.id, near.map(entry => entry.id));
    const clip = staticClips ? clipFor(voice) : voice.clips[state.passage];
    const head = el("div", undefined, "voice-head");
    const text = el("div");
    text.append(el("strong", voiceName(voice.id)));
    if (clip?.sentence) text.append(el("small", data.sentences[state.passage][clip.sentence]));
    const controls = el("div", undefined, "voice-controls");
    controls.append(playButton(voice));
    if (!staticClips) {
      const full = clip && { url: `audio/${state.passage}/${voice.id}.wav` };
      controls.append(playButton(voice, "Full reading", full));
    }
    head.append(text, controls);
    const choice = choices.get(state.near);
    detail.append(head, el("h3", choice.heading));
    if (!near.length) {
      detail.append(el("p", `${voiceName(voice.id)} has no values for this distance.`, "panel-note"));
      return;
    }
    const list = el("ol", undefined, "ranked");
    near.forEach(({ id, distance }, index) => {
      const item = el("li");
      const name = el("button", voiceName(id), "link");
      name.type = "button";
      name.onclick = () => choose(id);
      const gap = el("span", distance.toFixed(2), "record");
      gap.title = choice.note;
      item.append(el("span", String(index + 1), "rank-number"), name, gap, playButton(voices.get(id)));
      list.append(item);
    });
    detail.append(list);
  }

  function render() {
    xSelect.value = state.x;
    ySelect.value = state.y;
    passageSelect.value = state.passage;
    nearSelect.value = state.near;
    const [x, y] = [axes.get(state.x), axes.get(state.y)];
    const points = currentPoints();
    scatter.update(points, { x: { id: x.id, label: x.title }, y: { id: y.id, label: y.title } });
    renderDetail(points);
  }

  function choose(id) {
    state.selected = id;
    save();
    render();
  }

  xSelect.addEventListener("change", () => { state.x = xSelect.value; save(); render(); });
  ySelect.addEventListener("change", () => { state.y = ySelect.value; save(); render(); });
  passageSelect.addEventListener("change", () => { state.passage = passageSelect.value; save(); render(); });
  nearSelect.addEventListener("change", () => { state.near = nearSelect.value; save(); render(); });
  render();

  return {
    // Ranking scores (0–1) keyed by study voice ID color the chart.
    setScores(next) {
      scores = next;
      render();
    },
  };
}
