import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import {
  FINALISTS, History, PosteriorView, RootCache, bald, baldBound, choosePair, kthLargest, nextPair,
  parseStrategy, randomPair, randomSource,
} from "../web/acquire.mjs";
import { PoolGeometry } from "../web/geometry.mjs";
import { GpModel, GpSpace, makeRng } from "../web/gp.mjs";
import { SHORTLIST, ranking, shortlist, shortlists } from "../web/shortlist.mjs";
import { Checker, SCORE_TOLERANCE } from "./acquire-parity.mjs";
import { TOLERANCE } from "./gp-parity.mjs";

const fixture = name => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), "utf8"));
const SCORES = ["covariance", "diag", "sample", "baldVariance", "baldBound", "baldScore", "maxvarVariance",
  "differenceUcb", "selectorMedian", "kernelMedian"];

for (const name of ["rules-parity-small.json", "rules-parity-shaped.json"]) {
  test(`pair rules and shortlists match Python exactly (${name})`, () => {
    const reference = fixture(name);
    const checker = new Checker(reference);
    for (const state of reference.states) checker.check(state);
    assert.deepEqual(checker.mismatches, []);
    assert.equal(checker.counts.matched, checker.counts.choices);
    assert.ok(checker.counts.choices > 400 && checker.counts.shortlists > 10);
    for (const key of SCORES) assert.ok(checker.errors[key] < SCORE_TOLERANCE, `${key}: ${checker.errors[key]}`);
    assert.ok(checker.errors.modelMean < TOLERANCE, `model mean: ${checker.errors.modelMean}`);
  });
}

function pool(n, seed = "pool", d = 4) {
  const rng = makeRng(seed);
  return Array.from({ length: n }, () => Array.from({ length: d }, () => 2 * rng.normal()));
}

function session(rows, strategy, count, seed = "session") {
  const options = strategy.modelOptions ?? parseStrategy(strategy).modelOptions;
  const rawInputs = options.inputs === "pc10+raw"
    ? { raw: Float64Array.from(pool(rows.length, "raw", 3).flat()), rawNames: ["A", "B", "C"] }
    : {};
  const space = new GpSpace(rows, rows.length, undefined, rawInputs);
  const geometry = new PoolGeometry(rows);
  const model = new GpModel(space, { evidence: "ep", ...options });
  const roots = new RootCache();
  const answers = makeRng(`${seed}:answers`);
  const history = [];
  const results = [];
  for (let t = 0; t < count; t++) {
    const result = nextPair(model, strategy, `${seed}:${t}`, history, { geometry, roots });
    if (!result) break;
    results.push(result);
    const [i, j] = result.pair;
    history.push([i, j]);
    model.add(i, j, rows[i][0] + answers.normal() > rows[j][0]);
  }
  return { model, history, results, geometry, space };
}

test("the finalists parse from the Python config and match FINALISTS", () => {
  const configs = JSON.parse(readFileSync(new URL("../bench/configs/round2-final.json", import.meta.url), "utf8"));
  for (const name of Object.keys(FINALISTS)) {
    const config = configs.find(c => c.name === name);
    assert.deepEqual(parseStrategy(config), parseStrategy(name));
  }
  const mix = parseStrategy("mix-bald50-modes50-w40+ep");
  assert.deepEqual([mix.mixRules, mix.mixCdf, mix.warmup, mix.explore], [["bald", "modes"], [0.5, 1], 40, "random"]);
  const mv = parseStrategy("mv-f0.3-b2+ep");
  assert.deepEqual(mv.knobs.maxvar, { top_fraction: 0.3, beta: 2 });
  const tt = parseStrategy("tt-b0.5-e0.15-cov+ep");
  assert.deepEqual([tt.explore, tt.knobs["top-two-thompson"]], ["coverage", { beta: 0.5, temperature: 1 }]);
  assert.deepEqual(mv.modelOptions, { evidence: "ep" });
});

test("strategy configs that cannot be honoured are rejected", () => {
  const base = { name: "x", model: "gp", rule: "maxvar" };
  for (const [config, pattern] of [
    [{ ...base, rule: "eubo" }, /not ported/],
    [{ ...base, rule_options: { schedule: [] } }, /unknown rule_options/],
    [{ ...base, rule: "mix", rule_options: { mix: { bald: 0 } } }, /positive/],
    [{ ...base, rule: "mix", rule_options: { mix: { eubo: 1 } } }, /unknown mix/],
    [{ ...base, rule_options: { mix: { bald: 1 } } }, /never uses the mix/],
    [{ ...base, warmup: 10, rule_options: { warmup: 5 } }, /either as a field/],
    [{ ...base, rule_options: { maxvar: { top_fraction: 0 } } }, /top_fraction/],
    [{ ...base, rule_options: { modes: { draws: 1.5 } } }, /draws/],
    [{ ...base, rule_options: { explore: "bald" } }, /explore/],
    [{ ...base, epsilon: 2 }, /epsilon/],
    [{ ...base, model: "item" }, /gp model/],
    ["no-such-strategy", /unknown strategy/],
  ]) assert.throws(() => parseStrategy(config), pattern);
});

test("the BALD bound holds above the score over a grid of means", () => {
  for (const lapse of [0, 0.04, 0.1, 0.2]) {
    for (const v of [1e-6, 0.01, 0.3, 1, 5, 40]) {
      const bound = baldBound(v, lapse);
      for (let m = -6; m <= 6; m += 0.05) assert.ok(bald(m, v, lapse) <= bound + 1e-12, `lapse ${lapse} v ${v} m ${m}`);
    }
  }
});

test("kthLargest agrees with sorting, with ties and infinities", () => {
  const rng = makeRng("kth");
  const values = Float64Array.from({ length: 5000 }, (_, i) => (i % 7 === 0 ? -Infinity : Math.round(rng.normal() * 50)));
  const sorted = Float64Array.from(values).sort().reverse();
  for (const k of [1, 2, 10, 2000, 4000, 5000]) assert.equal(kthLargest(values, k), sorted[k - 1]);
});

test("every finalist plays distinct unasked pairs until the pair space runs out", () => {
  const rows = pool(7);
  for (const name of Object.keys(FINALISTS)) {
    const { history, results } = session(rows, name, 30);
    assert.equal(history.length, 21, name);   // all 7·6/2 pairs, then null
    assert.equal(new History(7, history).count, 21);
    for (const { pair, rule } of results) {
      assert.notEqual(pair[0], pair[1]);
      assert.ok(typeof rule === "string");
    }
  }
});

test("pairs are reproducible from the seed, and presentation order is randomized", () => {
  const rows = pool(30);
  for (const name of Object.keys(FINALISTS)) {
    const a = session(rows, name, 12, "same");
    const b = session(rows, name, 12, "same");
    assert.deepEqual(a.results, b.results);
    const c = session(rows, name, 12, "other");
    assert.notDeepEqual(a.results.map(r => r.pair), c.results.map(r => r.pair));
  }
  // One posterior, many seeds: both orders of the best BALD pair appear.
  const { model, history, geometry } = session(rows, "mix-bald50-modes50-w40+ep", 5);
  const strategy = { ...parseStrategy("mix-bald50-modes50-w40+ep"), epsilon: 0 };
  const view = new PosteriorView(model);
  const firsts = new Set();
  for (let s = 0; s < 20; s++) {
    const { pair, rule } = choosePair({ strategy, view, history, random: randomSource(view, makeRng(s)), geometry });
    assert.equal(rule, "bald");
    firsts.add(pair[0]);
  }
  assert.equal(firsts.size, 2);
});

test("the mix plays BALD through the warmup, then both of its rules; exploration follows epsilon", () => {
  const rows = pool(40);
  const { results } = session(rows, "mix-bald50-modes50-w40+ep", 70);
  const rules = results.map(r => r.rule);
  assert.ok(rules.slice(0, 40).every(rule => rule === "bald" || rule === "random"));
  assert.ok(rules.slice(40).includes("modes") && rules.slice(40).includes("bald"));
  assert.ok(rules.includes("random"));
  const quiet = { ...parseStrategy("tt-b0.5-e0.15-cov+ep"), epsilon: 0 };
  assert.ok(session(rows, quiet, 15).results.every(r => r.rule === "top-two-thompson"));
  const tt = session(rows, "tt-b0.5-e0.15-cov+ep", 60).results.map(r => r.rule);
  assert.ok(tt.includes("coverage") && !tt.includes("random"));
});

test("random pairs are unasked, and none is returned once every pair was asked", () => {
  const n = 6;
  const history = new History(n);
  const random = { uniform: makeRng("pairs").uniform };
  for (let k = 0; k < 15; k++) {
    const [i, j] = randomPair(history, random);
    assert.ok(!history.wasAsked(i, j));
    history.record(i, j);
  }
  assert.equal(randomPair(history, random), null);
  // A uniform just below 1 still maps to a valid voice.
  const edge = { uniform: () => 1 - Number.EPSILON / 2 };
  const [i, j] = randomPair(new History(n), edge);
  assert.ok(i < n && j < n && i !== j);
  assert.throws(() => new History(n, [[0, 0]]), /two different/);
});

test("draws use the cached prior root and reproduce from their normals", () => {
  const rows = pool(25);
  const { model } = session(rows, "tt-b0.5-e0.15-cov+ep", 12);
  const roots = new RootCache();
  const view = new PosteriorView(model, roots);
  const root = view.priorRoot();
  assert.equal(new PosteriorView(model, roots).priorRoot(), root);
  const rng = makeRng("draw");
  const z0 = Float64Array.from({ length: 25 }, () => rng.normal());
  const z = Float64Array.from({ length: model.T }, () => rng.normal());
  assert.deepEqual(view.drawFromNormals(z0, z), view.drawFromNormals(z0, z));
  const replay = makeRng("draw");
  assert.deepEqual(view.draw(replay), view.drawFromNormals(z0, z));
  // Draws computed together equal the same draws one at a time, bit for bit (6: one partial block).
  const together = makeRng("batch");
  const apart = makeRng("batch");
  assert.deepEqual(view.draws(together, 6, 1.5), Array.from({ length: 6 }, () => view.draw(apart, 1.5)));
  // The average of many draws approaches the posterior mean.
  const sum = new Float64Array(25);
  const count = 4000;
  for (let s = 0; s < count; s++) view.draw(rng).forEach((value, i) => { sum[i] += value / count; });
  const sd = view.diag().map(Math.sqrt);
  sum.forEach((value, i) => assert.ok(Math.abs(value - view.mean[i]) < 5 * sd[i] / Math.sqrt(count)));
});

test("shortlists: plain is the top 10, spacing keeps its distance, kNN lists local maxima", () => {
  const rows = pool(120, "shortlist", 3);
  const geometry = new PoolGeometry(rows);
  const space = new GpSpace(rows);
  const rng = makeRng("mean");
  const mean = Float64Array.from({ length: 120 }, () => rng.normal());
  const order = ranking(mean);
  const lists = shortlists(mean, geometry, space.medianDistance);
  assert.deepEqual(lists.plain, Array.from(order.subarray(0, SHORTLIST)));
  for (const list of Object.values(lists)) {
    assert.equal(list.length, SHORTLIST);
    assert.equal(new Set(list).size, SHORTLIST);
  }
  const spacing = 0.6 * space.medianDistance;
  const spaced = lists["spacing-0.6"];
  const n = geometry.n;
  const apart = spaced.filter((v, k) => spaced.slice(0, k).every(u => geometry.distance[u * n + v] >= spacing));
  assert.ok(apart.length >= 1 && spaced.slice(0, apart.length).every((v, k) => v === apart[k]));
  const neighbors = geometry.neighbors(10);
  for (const voice of lists["knn-10"].slice(0, 1)) {
    for (let q = 0; q < 10; q++) assert.ok(mean[voice] > mean[neighbors[voice * 10 + q]]);
  }
  assert.throws(() => shortlist("knn-0", mean, geometry, space.medianDistance), /invalid/);
  assert.throws(() => shortlist("draws", mean, geometry, space.medianDistance), /unknown/);
});
