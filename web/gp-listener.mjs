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
  if (!best) return null;
  // The rules often put the model's favourite first; a random side keeps position out of it.
  // Order by clip ID first so the side depends on neither the rule's order nor the voices'.
  const [low, high] = best.a.id < best.b.id ? [best.a, best.b] : [best.b, best.a];
  return hash(`${trial.seed}:side:${best.key}`) % 2 ? { a: high, b: low } : { a: low, b: high };
}

// About one trial in `every` (from `warmup` votes on) replays an earlier decisive vote with the
// same clips on swapped sides, to measure how consistent the listener is. Each vote is replayed
// at most once, only from at least `gap` votes back, in the current task and with neither voice
// hidden. Returns { a, b, repeatOf } or null.
export function repeatPair(clips, votes, task, sessionSeed, exclusions = [],
  { every = 20, warmup = 20, gap = 10 } = {}) {
  if (votes.length < warmup || hash(`${sessionSeed}:${votes.length}:repeat`) % every) return null;
  const hidden = new Set(exclusions.map(({ voice }) => voice));
  const repeated = new Set(votes.map(vote => vote.repeat_of).filter(Number.isInteger));
  const byId = new Map(clips.map(clip => [clip.id, clip]));
  const candidates = [];
  votes.slice(0, Math.max(0, votes.length - gap)).forEach((vote, index) => {
    if ((vote.answer !== "a" && vote.answer !== "b") || vote.task !== task) return;
    if (Number.isInteger(vote.repeat_of) || repeated.has(index)) return;
    if (hidden.has(vote.a.voice) || hidden.has(vote.b.voice)) return;
    const a = byId.get(vote.a.clip);
    const b = byId.get(vote.b.clip);
    if (a && b) candidates.push({ a: b, b: a, repeatOf: index });
  });
  if (!candidates.length) return null;
  return candidates[hash(`${sessionSeed}:${votes.length}:pick`) % candidates.length];
}
