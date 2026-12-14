import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { groupRows, nearest, neighborChoices, visibleAxes } from "../web/neighbors.mjs";
import { poolFromVoices } from "../web/voices-model.mjs";

const fixture = name => JSON.parse(readFileSync(new URL(`fixtures/${name}`, import.meta.url), "utf8"));
const base = fixture("explorer-small.json");
const withEmbeddings = fixture("explorer-small-emb.json");

function assertSamePool(first, second) {
  assert.deepEqual(second.ids, first.ids);
  assert.deepEqual(second.rawNames, first.rawNames);
  assert.deepEqual([second.n, second.d], [first.n, first.d]);
  assert.deepEqual(Array.from(second.pcs), Array.from(first.pcs));
  assert.deepEqual(Array.from(second.raw), Array.from(first.raw));
}

test("embedding axes leave the model pool unchanged", () => {
  const pool = poolFromVoices(base);
  assert.equal(pool.n, 7);
  assert.ok(!pool.index.has("spk5"));
  assertSamePool(pool, poolFromVoices(withEmbeddings));
});

test("the real voices-emb.json gives the same pool", {
  skip: !(process.env.EXPLORER_VOICES && process.env.EXPLORER_VOICES_EMB)
    && "set EXPLORER_VOICES and EXPLORER_VOICES_EMB to compare the real files",
}, () => {
  const read = path => JSON.parse(readFileSync(path, "utf8"));
  assertSamePool(poolFromVoices(read(process.env.EXPLORER_VOICES)),
    poolFromVoices(read(process.env.EXPLORER_VOICES_EMB)));
});

test("choices are the visible axes, all PCA components and each embedding group", () => {
  const choices = neighborChoices(withEmbeddings.axes);
  assert.deepEqual(choices.map(choice => choice.label),
    ["These two axes", "PCA (all 3)", "ECAPA embedding (4)", "WavLM speaker embedding (3)"]);
  assert.equal(choices[0].value, visibleAxes);
  assert.equal(choices[0].indices, null);
  assert.deepEqual(choices.slice(1).map(choice => choice.indices), [[0, 1, 2], [6, 7, 8, 9], [10, 11, 12]]);
  assert.deepEqual(neighborChoices(base.axes).map(choice => choice.label), ["These two axes", "PCA (all 3)"]);
});

test("group neighbors use Euclidean distance over every axis in the group", () => {
  const [, pca, ecapa] = neighborChoices(withEmbeddings.axes);
  for (const [choice, passage] of [[pca, "grandfather"], [ecapa, "grandfather"], [ecapa, "rainbow"]]) {
    const rows = groupRows(withEmbeddings.voices, passage, choice.indices);
    const voicesInPassage = withEmbeddings.voices.filter(voice => voice.values[passage]);
    assert.deepEqual(rows.map(row => row.id), voicesInPassage.map(voice => voice.id));
    const values = new Map(voicesInPassage.map(voice => [voice.id, choice.indices.map(i => voice.values[passage][i])]));
    const origin = values.get("spk1");
    const expected = [...values].filter(([id]) => id !== "spk1")
      .map(([id, coords]) => ({ id, distance: Math.hypot(...coords.map((value, k) => value - origin[k])) }))
      .sort((a, b) => a.distance - b.distance);
    const got = nearest(rows, "spk1", 3);
    assert.deepEqual(got.map(entry => entry.id), expected.slice(0, 3).map(entry => entry.id));
    got.forEach((entry, k) => assert.ok(Math.abs(entry.distance - expected[k].distance) < 1e-12));
  }
});

test("embedding neighbors agree across passages", () => {
  const ecapa = neighborChoices(withEmbeddings.axes)[2];
  const both = new Set(withEmbeddings.voices.filter(v => v.values.grandfather && v.values.rainbow).map(v => v.id));
  const rows = passage => groupRows(withEmbeddings.voices, passage, ecapa.indices).filter(row => both.has(row.id));
  assert.deepEqual(nearest(rows("grandfather"), "spk4", 4), nearest(rows("rainbow"), "spk4", 4));
});

test("visible-axis neighbors scale each axis by its spread", () => {
  // y spreads about 100 times wider than x, so once scaled a gap of 50 in y is smaller than a gap
  // of 1 in x; unscaled, it is the other way round.
  const rows = [
    { id: "o", coords: [0, 0] }, { id: "x", coords: [1, 0] }, { id: "y", coords: [0, 50] },
    { id: "a", coords: [-1, 100] }, { id: "b", coords: [0, -150] },
  ];
  assert.deepEqual(nearest(rows, "o", 2, { standardize: true }).map(entry => entry.id), ["y", "x"]);
  assert.deepEqual(nearest(rows, "o", 2).map(entry => entry.id), ["x", "y"]);
  const sx = Math.sqrt(rows.reduce((sum, row) => sum + row.coords[0] ** 2, 0) / rows.length);
  assert.ok(Math.abs(nearest(rows, "o", 4, { standardize: true }).find(e => e.id === "x").distance - 1 / sx) < 1e-12);
});

test("missing origin or missing values give no neighbors", () => {
  assert.deepEqual(nearest([{ id: "a", coords: [0] }], "z", 3), []);
  const voices = [
    { id: "a", values: { grandfather: [0, 1] } },
    { id: "b", values: { grandfather: [0, null] } },
    { id: "c", values: { rainbow: [1, 1] } },
  ];
  assert.deepEqual(groupRows(voices, "grandfather", [0, 1]).map(row => row.id), ["a"]);
  assert.deepEqual(nearest(groupRows(voices, "grandfather", [0, 1]), "a", 3), []);
});
