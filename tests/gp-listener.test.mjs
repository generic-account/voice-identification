import assert from "node:assert/strict";
import { test } from "node:test";
import { clipsForPair, prepareTrial, repeatPair } from "../web/gp-listener.mjs";
import { rankPosterior } from "../web/preferences.mjs";

const ids = ["a", "b", "c", "d", "e", "f", "g", "h"];
const pool = { ids, n: ids.length, index: new Map(ids.map((id, i) => [id, i])) };
function clip(voice, sentence, task = "grandfather", script = "script") {
  return { id: `${task}:${script}:${sentence}:${voice}`, voice: `clac:${voice}`, task, script, sentence };
}
const a1 = clip("a", 1);
const b1 = clip("b", 1);
const a2 = clip("a", 2);
const b2 = clip("b", 2);
const clips = [
  a1, b1, a2, b2, clip("c", 1, "grandfather", "different-script"), clip("d", 3),
  clip("e", 3), clip("f", 1, "rainbow"), clip("h", 1, "rainbow"),
];
function vote(answer, a = a1, b = b1) {
  const side = ({ id, voice }) => ({ clip: id, voice });
  return { answer, task: a.task, script: a.script, sentence: a.sentence, a: side(a), b: side(b) };
}

test("trial counts every valid presented pair and fits only choices", () => {
  const votes = [
    vote("both"), vote("neither"), vote("skip"), vote("b"), vote("a", b1, a1),
    vote("a", a1, a2), vote("b", a1, clip("unknown", 1)),
  ];
  const trial = prepareTrial(clips, pool, votes, "grandfather", "session", [{ voice: "clac:e" }]);
  assert.deepEqual(trial.history, [[0, 1], [0, 1], [0, 1], [0, 1], [1, 0]]);
  assert.deepEqual(trial.comparisons, [[0, 1, false], [1, 0, true]]);
  assert.deepEqual(trial.blocked, [2, 3, 4, 5, 6, 7]);
  assert.equal(trial.trial, 5);
  assert.equal(trial.seed, "session:5");
});

test("mixed uses the other task first and falls back when it has no eligible sentence", () => {
  assert.equal(prepareTrial(clips, pool, [], "mixed", "session").task, "grandfather");
  const votes = [vote("skip")];
  const rainbow = prepareTrial(clips, pool, votes, "mixed", "session");
  assert.equal(rainbow.task, "rainbow");
  assert.deepEqual(rainbow.blocked, [0, 1, 2, 3, 4, 6]);
  assert.equal(prepareTrial(clips, pool, votes, "mixed", "session", [{ voice: "clac:h" }]).task,
    "grandfather");
});

test("clip choice resumes deterministically, avoids heard clips, and randomizes sides", () => {
  const trial = prepareTrial(clips, pool, [vote("skip", b1, a1)], "grandfather", "session");
  const chosen = clipsForPair(trial, [1, 0]);
  assert.deepEqual(new Set([chosen.a, chosen.b]), new Set([a2, b2]));
  assert.deepEqual(clipsForPair(trial, [0, 1]), chosen, "the side does not follow the rule's order");
  assert.equal(clipsForPair(trial, [0, 3]), null);
  assert.equal(clipsForPair(trial, [0, 2]), null);

  const first = prepareTrial(clips, pool, [], "grandfather", "session");
  const resumed = prepareTrial([...clips].reverse(), pool, [], "grandfather", "session");
  assert.deepEqual(clipsForPair(first, [0, 1]), clipsForPair(resumed, [0, 1]));
});

test("posterior ranks only eligible, compared voices with scores and keeps their records", () => {
  const votes = [vote("a"), vote("skip"), vote("a", clip("d", 3), clip("e", 3))];
  const eligible = new Set(["clac:a", "clac:b", "clac:d"]);
  const scores = new Map([["clac:a", -1], ["clac:b", 1], ["clac:d", 2]]);
  assert.deepEqual(rankPosterior(votes, eligible, scores), [
    { voice: "clac:b", wins: 0, losses: 1, score: 1, rank: 1 },
    { voice: "clac:a", wins: 1, losses: 0, score: -1, rank: 2 },
  ]);
});

test("sides are roughly balanced across trials", () => {
  let first = 0;
  for (let n = 0; n < 400; n++) {
    const trial = { ...prepareTrial(clips, pool, [], "grandfather", "session"), seed: `s:${n}` };
    if (clipsForPair(trial, [0, 1]).a.voice === "clac:a") first += 1;
  }
  assert.ok(first > 160 && first < 240, `voice a first ${first}/400`);
});

test("repeats replay an earlier decisive vote with swapped sides, once, after the warmup", () => {
  const filler = n => Array.from({ length: n }, () => vote("skip", a2, b2));
  const decisive = vote("a", a1, b1);
  const find = (votes, options) => {
    for (let s = 0; s < 400; s++) {
      const result = repeatPair(clips, votes, "grandfather", `seed${s}`, [], options);
      if (result) return result;
    }
    return null;
  };
  assert.equal(find(filler(19).concat()), null, "no repeats before the warmup");
  const votes = [decisive, ...filler(25)];
  const repeat = find(votes);
  assert.deepEqual(repeat, { a: b1, b: a1, repeatOf: 0 });
  assert.equal(find(votes, { gap: 30 }), null, "only votes at least gap back");
  assert.equal(find([...votes, { ...vote("b", b1, a1), repeat_of: 0 }]), null, "each vote is repeated once");
  assert.equal(find(votes.map(v => ({ ...v, task: "rainbow" }))), null, "only the current task");
  for (let s = 0; s < 400; s++) {
    assert.equal(repeatPair(clips, votes, "grandfather", `seed${s}`, [{ voice: "clac:b" }]), null);
  }
  let fired = 0;
  for (let s = 0; s < 2000; s++) fired += Boolean(repeatPair(clips, votes, "grandfather", `x${s}`));
  assert.ok(fired > 60 && fired < 140, `about 1 in 20, got ${fired}/2000`);
});
