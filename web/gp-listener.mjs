import { compareKey, hash, playlistTasks } from "./pairs.mjs";
import { speakerId, votesToComparisons } from "./voices-model.mjs";

// Winner of the round-2 final comparison (confirm seeds, 400 comparisons). See
// docs/research/search-round-2.md.
export const LISTENER_STRATEGY = "mix-bald50-modes50-w40+ep-rawmix";

function taskClips(clips, pool, task, hidden) {
  const groups = new Map();
  for (const clip of clips) {
    if (clip.task !== task) continue;
    const voice = pool.index.get(speakerId(clip.voice));
    if (voice === undefined || hidden.has(voice)) continue;
    const sentence = JSON.stringify([clip.script, clip.sentence]);
    if (!groups.has(sentence)) groups.set(sentence, new Map());
    const group = groups.get(sentence);
    if (!group.has(voice)) group.set(voice, []);
    group.get(voice).push(clip);
  }
  const byVoice = new Map();
  for (const [sentence, group] of groups) {
    if (group.size < 2) continue;
    for (const [voice, entries] of group) {
      if (!byVoice.has(voice)) byVoice.set(voice, new Map());
      byVoice.get(voice).set(sentence, entries);
    }
  }
  return byVoice;
}

export function prepareTrial(clips, pool, votes, playlist, sessionSeed, exclusions = []) {
  const history = [];
  const heard = new Set();
  for (const { a, b } of votes) {
    heard.add(compareKey(a.clip, b.clip));
    const i = pool.index.get(speakerId(a.voice));
    const j = pool.index.get(speakerId(b.voice));
    if (i !== undefined && j !== undefined && i !== j) history.push([i, j]);
  }
  const hidden = new Set(exclusions.map(({ voice }) => pool.index.get(speakerId(voice))));
  const tasks = playlistTasks(playlist, votes);
  let [task] = tasks;
  let byVoice = taskClips(clips, pool, task, hidden);
  if (!byVoice.size && tasks.length > 1) {
    task = tasks[1];
    byVoice = taskClips(clips, pool, task, hidden);
  }
  const blocked = [];
  for (let i = 0; i < pool.n; i++) if (!byVoice.has(i)) blocked.push(i);
  const trial = history.length;
  return {
    task, history, blocked, byVoice, heard, trial, seed: `${sessionSeed}:${trial}`,
    comparisons: votesToComparisons(votes, pool).comparisons,
  };
}

export function clipsForPair(trial, [i, j]) {
  const first = trial.byVoice.get(i);
  const second = trial.byVoice.get(j);
  if (!first || !second || i === j) return null;
  let best;
  for (const [sentence, clips] of first) {
    for (const b of second.get(sentence) ?? []) {
      for (const a of clips) {
        const key = compareKey(a.id, b.id);
        const repeat = Number(trial.heard.has(key));
        const order = hash(trial.seed + key);
        if (!best || repeat < best.repeat || (repeat === best.repeat &&
            (order < best.order || (order === best.order && key < best.key)))) {
          best = { a, b, repeat, order, key };
        }
      }
    }
  }
  return best ? { a: best.a, b: best.b } : null;
}
