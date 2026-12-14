export function compareKey(a, b) {
  return JSON.stringify([a, b].sort());
}

export function hash(value) {
  let result = 2166136261;
  for (const character of value) {
    result = Math.imul(result ^ character.charCodeAt(0), 16777619);
  }
  return result >>> 0;
}

export function playlistTasks(playlist, votes) {
  if (playlist !== "mixed") return [playlist];
  return votes.at(-1)?.task === "grandfather"
    ? ["rainbow", "grandfather"] : ["grandfather", "rainbow"];
}

// Given the same catalog and vote history, a session resumes at the same pair.
export function nextPair(clips, votes, task, seed) {
  if (task === "mixed") {
    const [first, second] = playlistTasks(task, votes);
    return nextPair(clips, votes, first, seed) ?? nextPair(clips, votes, second, seed);
  }
  const groups = new Map();
  const seenClips = new Set();
  const seenVoices = new Set();
  const exposure = new Map();
  for (const vote of votes) {
    seenClips.add(compareKey(vote.a.clip, vote.b.clip));
    if (vote.task !== task) continue;
    seenVoices.add(compareKey(vote.a.voice, vote.b.voice));
    for (const side of [vote.a, vote.b]) {
      exposure.set(side.voice, (exposure.get(side.voice) ?? 0) + 1);
    }
  }
  for (const clip of clips) {
    if (clip.task !== task) continue;
    const key = JSON.stringify([clip.script, clip.sentence]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(clip);
  }

  const salt = `${seed}:${task}:${votes.length}`;
  let best;
  // Only consider pairs at the lowest available combined exposure in each
  // sentence group. Among those, favor a pairing we haven't heard before.
  for (const group of groups.values()) {
    const sorted = group.map(clip => ({
      clip, count: exposure.get(clip.voice) ?? 0, order: hash(salt + clip.id),
    })).sort((a, b) => a.count - b.count || a.order - b.order || a.clip.id.localeCompare(b.clip.id));
    for (let i = 0; i < sorted.length - 1; i++) {
      const first = sorted[i];
      if (best && first.count + sorted[i + 1].count > best.count) break;
      for (let j = i + 1; j < sorted.length; j++) {
        const second = sorted[j];
        const count = first.count + second.count;
        if (best && count > best.count) break;
        const a = first.clip;
        const b = second.clip;
        if (a.voice === b.voice || seenClips.has(compareKey(a.id, b.id))) continue;
        const repeat = Number(seenVoices.has(compareKey(a.voice, b.voice)));
        const order = hash(salt + compareKey(a.id, b.id));
        if (!best || count < best.count || (count === best.count &&
            (repeat < best.repeat || (repeat === best.repeat && order < best.order)))) {
          best = { a, b, count, repeat, order };
        }
        // A group can have thousands of speakers with equal exposure on the
        // first round. One partner of each novelty class per first clip suffices.
        if (!repeat) break;
      }
    }
  }
  if (!best) return null;
  return hash(salt + "side" + compareKey(best.a.id, best.b.id)) % 2
    ? { a: best.a, b: best.b } : { a: best.b, b: best.a };
}
