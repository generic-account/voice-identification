// Run with: node --test tests/
import assert from "node:assert/strict";
import { test } from "node:test";
import { nextPair } from "../web/pairs.mjs";

const answers = ["a", "b", "both", "neither", "skip"];

function catalog(voices = 5, sentences = 3) {
  const clips = [];
  for (const task of ["grandfather", "rainbow"]) {
    for (let v = 0; v < voices; v++) {
      for (let s = 1; s <= sentences; s++) {
        clips.push({ id: `${task}-v${v}-s${s}`, voice: `v${v}`, task, script: `${task}-script`, sentence: s });
      }
    }
  }
  return clips;
}

function vote(pair, answer) {
  return {
    task: pair.a.task, script: pair.a.script, sentence: pair.a.sentence, answer,
    a: { clip: pair.a.id, voice: pair.a.voice }, b: { clip: pair.b.id, voice: pair.b.voice },
  };
}

function playToEnd(clips, playlist, seed) {
  const votes = [];
  const pairs = [];
  for (let pair; (pair = nextPair(clips, votes, playlist, seed));) {
    pairs.push(pair);
    votes.push(vote(pair, answers[votes.length % answers.length]));
  }
  return pairs;
}

test("pairs read the same sentence in two different voices", () => {
  for (const pair of playToEnd(catalog(), "mixed", "seed")) {
    assert.notEqual(pair.a.voice, pair.b.voice);
    assert.equal(pair.a.task, pair.b.task);
    assert.equal(pair.a.script, pair.b.script);
    assert.equal(pair.a.sentence, pair.b.sentence);
  }
});

test("each clip pair is offered once, then the playlist ends", () => {
  const voices = 5, sentences = 3;
  for (const playlist of ["grandfather", "rainbow", "mixed"]) {
    const pairs = playToEnd(catalog(voices, sentences), playlist, "seed");
    const keys = pairs.map(pair => [pair.a.id, pair.b.id].sort().join("|"));
    assert.equal(new Set(keys).size, keys.length);
    const perTask = sentences * voices * (voices - 1) / 2;
    assert.equal(pairs.length, playlist === "mixed" ? 2 * perTask : perTask);
  }
});

test("a saved session resumes at the same pair", () => {
  const clips = catalog();
  const first = playToEnd(clips, "mixed", "seed").map(pair => [pair.a.id, pair.b.id]);
  const second = playToEnd(clips, "mixed", "seed").map(pair => [pair.a.id, pair.b.id]);
  assert.deepEqual(first, second);
  const other = playToEnd(clips, "mixed", "other").map(pair => [pair.a.id, pair.b.id]);
  assert.notDeepEqual(first, other);
});

test("mixed playlists alternate passages while both have pairs", () => {
  const pairs = playToEnd(catalog(), "mixed", "seed");
  const tasks = pairs.slice(0, 20).map(pair => pair.a.task);
  for (let i = 1; i < tasks.length; i++) assert.notEqual(tasks[i], tasks[i - 1]);
});

test("every voice is heard before any voice is heard twice as often", () => {
  const voices = 6;
  const pairs = playToEnd(catalog(voices, 3), "grandfather", "seed");
  const exposure = new Map();
  for (const pair of pairs.slice(0, voices / 2)) {
    for (const side of [pair.a, pair.b]) exposure.set(side.voice, (exposure.get(side.voice) ?? 0) + 1);
  }
  assert.equal(exposure.size, voices);
});

test("single-passage playlists stay on their passage", () => {
  for (const playlist of ["grandfather", "rainbow"]) {
    assert(playToEnd(catalog(), playlist, "seed").every(pair => pair.a.task === playlist));
  }
});

test("fewer than two voices yields no pair", () => {
  assert.equal(nextPair(catalog(1), [], "mixed", "seed"), null);
});
