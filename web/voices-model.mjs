// Model inputs from the explorer's voices.json, and session votes as model comparisons.
// Mirrors bench/voices.py load_pool.
import { ndtr } from "./gp.mjs";
import { standardize } from "./standardize.mjs";

// Invert the lower normal tail, using symmetry to retain precision near 1.
function normalScore(p) {
  if (p === 0.5) return 0;
  const tail = Math.min(p, 1 - p);
  let lo = -10;
  let hi = 0;
  for (let i = 0; i < 58; i++) {
    const mid = (lo + hi) / 2;
    if (ndtr(mid) < tail) lo = mid;
    else hi = mid;
  }
  return (p > 0.5 ? -1 : 1) * (lo + hi) / 2;
}

// The 10 PCA components per voice: Grandfather values when present, else Rainbow. Voices with
// no values or any missing value are skipped, as load_pool does.
export function poolFromVoices(data) {
  const pcIndex = [];
  const rawIndex = [];
  data.axes.forEach((axis, i) => {
    if (axis.group === "PCA") pcIndex.push(i);
    if (axis.group === "Measurements") rawIndex.push(i);
  });
  if (!pcIndex.length) throw new Error("voices.json has no PCA axes");
  const ids = [];
  const rows = [];
  for (const voice of data.voices) {
    // Python's `a or b`: an empty list counts as missing too.
    const filled = values => (Array.isArray(values) && values.length ? values : null);
    const values = filled(voice.values?.grandfather) ?? filled(voice.values?.rainbow);
    if (values === null || values.some(value => value === null || value === undefined)) continue;
    ids.push(voice.id);
    rows.push(values);
  }
  const n = ids.length;
  const d = pcIndex.length;
  const pcs = new Float64Array(n * d);
  rows.forEach((values, i) => pcIndex.forEach((column, k) => {
    pcs[i * d + k] = Number(values[column]);
  }));
  const rawNames = rawIndex.map(column => data.axes[column].label);
  const m = rawNames.length;
  const scores = new Float64Array(n * m);
  const quantiles = Float64Array.from({ length: n }, (_, rank) => normalScore((rank + 0.5) / n));
  rawIndex.forEach((column, k) => {
    // Stable ordinal ranks: ties receive consecutive ranks in pool order.
    const order = Array.from({ length: n }, (_, i) => i);
    order.sort((i, j) => Number(rows[i][column]) - Number(rows[j][column]));
    order.forEach((voice, rank) => { scores[voice * m + k] = quantiles[rank]; });
  });
  const raw = standardize(scores, n, m);
  return { ids, pcs, n, d, raw, rawNames, index: new Map(ids.map((id, i) => [id, i])) };
}

// Votes record voices as "clac:<speaker>"; voices.json uses the bare speaker ID.
export const speakerId = voice => String(voice).replace(/^clac:/, "");

// Session votes → [first, second, choseFirst] in pool indices, in vote order.
// "a" means voice A was chosen and "b" means voice B was chosen. Both, Neither and Skip carry no
// comparison. Votes on voices outside the pool, or with the same voice twice, are counted
// in `skipped` by reason.
export function votesToComparisons(votes, pool) {
  const comparisons = [];
  const skipped = { noChoice: 0, unknownVoice: 0, sameVoice: 0 };
  for (const vote of votes) {
    if (vote?.answer !== "a" && vote?.answer !== "b") {
      skipped.noChoice += 1;
      continue;
    }
    const a = pool.index.get(speakerId(vote.a?.voice));
    const b = pool.index.get(speakerId(vote.b?.voice));
    if (a === undefined || b === undefined) {
      skipped.unknownVoice += 1;
      continue;
    }
    if (a === b) {
      skipped.sameVoice += 1;
      continue;
    }
    comparisons.push([a, b, vote.answer === "a"]);
  }
  return { comparisons, skipped };
}
