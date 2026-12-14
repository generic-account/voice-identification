import assert from "node:assert/strict";
import { test } from "node:test";
import { History, PosteriorView, choosePair, parseStrategy, randomSource } from "../web/acquire.mjs";
import { PoolGeometry } from "../web/geometry.mjs";
import { GpModel, GpSpace, makeRng } from "../web/gp.mjs";
import { shortlists } from "../web/shortlist.mjs";
import { GpClient } from "../web/gp-client.mjs";
import { createRefitMessageHandler } from "../web/gp-refit-worker.mjs";
import { DEFAULT_REFIT_LAG, createGpMessageHandler } from "../web/gp-worker.mjs";

const pcs = [[2.6, 0.5], [-0.7, -0.1], [-0.1, -0.8], [0.3, -1.4], [-0.4, 1]];
const history = "04 13 24 01 14 24 01 13 14 04 34 24 14 04 01 01 03 02 04 14 20 42"
  .split(" ").map(([a, b]) => [+a, +b, true]);

function localRefitter(inputs) {
  let reply;
  const handle = createRefitMessageHandler(message => { reply = structuredClone(message); });
  handle({ ...inputs, type: "init" });
  return {
    select(comparisons, searchState) {
      handle(structuredClone({ type: "selectRefit", comparisons, searchState }));
      if (reply.error) throw new Error(reply.error);
      return reply.result;
    },
    close() {},
  };
}

function harness(createRefitter = localRefitter) {
  const replies = new Map();
  let nextId = 0;
  const handle = createGpMessageHandler((result, transfer) => {
    // Exercise worker transfer semantics, including detachment of buffers.
    replies.set(result.id, structuredClone(result, { transfer }));
  }, createRefitter);
  return async message => {
    const id = nextId++;
    await handle(structuredClone({ ...message, id }));
    const reply = replies.get(id);
    replies.delete(id);
    assert.equal(reply.id, id);
    return reply;
  };
}

test("GP worker serves revision-tagged queries through init, append and history replacement", async () => {
  const send = harness();
  assert.match((await send({ type: "query", query: "mean" })).error, /initialize/);
  assert.deepEqual(await send({ type: "init", pcs, options: { refitLag: 0 }, revision: 4 }), { id: 1, revision: 4, result: { comparisons: 0 } });
  const direct = new GpModel(new GpSpace(pcs), { evidence: "ep" });
  assert.deepEqual((await send({ type: "query", query: "mean" })).result, direct.posterior.mean);
  assert.equal((await send({ type: "comparisons", comparisons: history.slice(0, 17), revision: 5 })).result.comparisons, 17);
  const early = await send({ type: "query", query: "mean", revision: 5 });
  assert.equal(early.revision, 5);
  assert.equal((await send({ type: "comparisons", comparisons: history, revision: 8 })).result.comparisons, history.length);
  for (const comparison of history) direct.add(...comparison);

  const query = async (name, args = {}) => {
    const { revision, result, error } = await send({ type: "query", query: name, revision: 8, ...args });
    assert.equal(error, undefined);
    assert.equal(revision, 8);
    return result;
  };
  const mean = await query("mean");
  assert.deepEqual(mean, direct.posterior.mean);
  mean[0] = 99;
  assert.deepEqual(await query("mean"), direct.posterior.mean);
  assert.deepEqual(await query("pairVariance", { pairs: [[0, 1], [1, 3], [4, 4]] }),
    direct.posterior.pairVariance([0, 1, 4], [1, 3, 4]));
  assert.deepEqual(await query("covariance", { index: Uint32Array.of(4, 1, 0) }), direct.posterior.covariance([4, 1, 0]));
  assert.deepEqual(await query("draws", { index: [0, 1, 0], count: 3, seed: "seed" }),
    direct.posterior.draws([0, 1, 0], 3, makeRng("seed")));
  assert.deepEqual(await query("hyper"), direct.hyper);

  const mismatch = await send({ type: "query", query: "mean", revision: 5 });
  assert.equal(mismatch.revision, 8);
  assert.match(mismatch.error, /unavailable/);
  assert.match((await send({ type: "comparisons", comparisons: history, revision: 7 })).error, /stale/);
  assert.match((await send({ type: "comparisons", comparisons: [], revision: 8 })).error, /already in use/);
  assert.equal((await send({ type: "comparisons", comparisons: history, revision: 8 })).result.comparisons, history.length);
  assert.match((await send({ type: "comparisons", comparisons: [...history, [0, 0, true]], revision: 9 })).error, /different/);
  assert.match((await send({ type: "query", query: "covariance", index: [5] })).error, /voice index/);
  assert.match((await send({ type: "query", query: "pairVariance", pairs: [[0]] })).error, /two voice indices/);
  assert.deepEqual(await query("mean"), direct.posterior.mean);

  const revised = [[4, 1, false], ...history.slice(0, 8)];
  assert.equal((await send({ type: "comparisons", comparisons: revised, revision: 9 })).result.comparisons, revised.length);
  const replay = new GpModel(new GpSpace(pcs), { evidence: "ep" }).restore(revised);
  assert.deepEqual((await send({ type: "query", query: "mean", revision: 9 })).result, replay.posterior.mean);
});

test("GP client correlates concurrent requests and reports worker failures", async () => {
  const worker = new EventTarget();
  const handle = createGpMessageHandler((reply, transfer) => worker.dispatchEvent(
    new MessageEvent("message", { data: structuredClone(reply, { transfer }) }),
  ));
  worker.postMessage = message => {
    // A fake browser queue feeds the real handler.
    const clone = structuredClone(message);
    queueMicrotask(() => handle(clone));
  };
  let terminated = false;
  worker.terminate = () => { terminated = true; };
  const client = new GpClient(worker);
  await client.init({ pcs });
  const prior = client.mean();
  const added = client.comparisons(history.slice(0, 2), 1);
  const posterior = client.mean(1);
  assert.deepEqual(await prior, { revision: 0, result: new Float64Array(pcs.length) });
  assert.deepEqual(await added, { revision: 1, result: { comparisons: 2 } });
  assert.equal((await posterior).revision, 1);
  await assert.rejects(client.mean(0), { message: "query revision is unavailable", revision: 1 });
  const pending = client.mean();
  worker.dispatchEvent(new Event("error"));
  await assert.rejects(pending, /worker failed/);
  await assert.rejects(client.hyper(), /worker failed/);
  assert.equal(terminated, true);
});

test("GP worker picks pairs and shortlists for the configured strategy, by revision", async () => {
  const rng = makeRng("worker-pool");
  const rows = Array.from({ length: 24 }, () => Array.from({ length: 3 }, () => 2 * rng.normal()));
  const comparisons = Array.from({ length: 14 }, (_, t) => [t % 24, (t * 5 + 3) % 24, t % 3 !== 0]);
  const send = harness();
  assert.match((await send({ type: "init", pcs: rows, strategy: "no-such-strategy" })).error, /unknown strategy/);
  const plain = harness();
  await plain({ type: "init", pcs: rows });
  assert.match((await plain({ type: "query", query: "nextPair", seed: 1 })).error, /with a strategy/);

  const name = "tt-b0.5-e0.15-cov+ep";
  assert.equal((await send({ type: "init", pcs: rows, strategy: name, options: { refitLag: 0 }, revision: 2 })).revision, 2);
  assert.equal((await send({ type: "comparisons", comparisons, revision: 3 })).result.comparisons, 14);
  const direct = new GpModel(new GpSpace(rows), { evidence: "ep" }).restore(comparisons);
  const geometry = new PoolGeometry(rows);
  const strategy = parseStrategy(name);
  const pairs = comparisons.map(([a, b]) => [a, b]);
  const expected = (seed, history = pairs, trial = undefined) => {
    const view = new PosteriorView(direct);
    return choosePair({ strategy, view, history, trial, geometry, random: randomSource(view, makeRng(seed)) });
  };
  for (const seed of ["s:14", 7, "s:15"]) {
    const reply = await send({ type: "query", query: "nextPair", seed, revision: 3 });
    assert.equal(reply.revision, 3);
    assert.deepEqual(reply.result, expected(seed));
  }
  // An explicit history (with a pair answered "Skip") and trial.
  const skipped = [...pairs, [0, 1]];
  assert.deepEqual((await send({ type: "query", query: "nextPair", seed: "x", history: skipped, trial: 15 })).result,
    expected("x", skipped, 15));
  assert.match((await send({ type: "query", query: "nextPair", seed: "x", history: [[0, 0]] })).error, /different voices/);
  assert.match((await send({ type: "query", query: "nextPair", history: skipped })).error, /seed/);
  assert.match((await send({ type: "query", query: "nextPair", seed: 1, revision: 2 })).error, /unavailable/);
  assert.deepEqual((await send({ type: "query", query: "shortlist", revision: 3 })).result,
    shortlists(direct.posterior.mean, geometry, direct.space.medianDistance));
  assert.deepEqual(Object.keys((await send({ type: "query", query: "shortlist", names: ["knn-10"] })).result), ["knn-10"]);
  assert.match((await send({ type: "query", query: "shortlist", names: ["draws"] })).error, /shortlists are/);
});

test("GP client forwards nextPair and shortlist queries", async () => {
  const worker = new EventTarget();
  const handle = createGpMessageHandler((reply, transfer) => worker.dispatchEvent(
    new MessageEvent("message", { data: structuredClone(reply, { transfer }) }),
  ));
  worker.postMessage = message => {
    const clone = structuredClone(message);
    queueMicrotask(() => handle(clone));
  };
  worker.terminate = () => {};
  const client = new GpClient(worker);
  await client.init({ pcs, strategy: "mv-f0.3-b2+ep" });
  await client.comparisons(history.slice(0, 6), 1);
  const { revision, result } = await client.nextPair("seed", undefined, 1);
  assert.equal(revision, 1);
  assert.equal(result.pair.length, 2);
  assert.ok(["maxvar", "random", "ucb"].includes(result.via));
  const lists = await client.shortlist(1);
  assert.deepEqual(Object.keys(lists.result), ["plain", "spacing-0.6", "knn-10", "knn-20"]);
  client.close();
});

test("nextPair and appends proceed during a refit until its fixed application count", async () => {
  const jobs = [];
  const send = harness(inputs => {
    const local = localRefitter(inputs);
    return {
      select(comparisons) {
        return new Promise(resolve => jobs.push({ comparisons, finish: () => resolve(local.select(comparisons)) }));
      },
      close() {},
    };
  });
  const options = { evidence: "ep", refitLag: 3 };
  const strategy = "mv-f0.3-b2+ep";
  await send({ type: "init", pcs, strategy, options });
  const direct = new GpModel(new GpSpace(pcs), options);
  const submit = T => send({ type: "comparisons", comparisons: history.slice(0, T), revision: T });
  const pair = T => send({ type: "query", query: "nextPair", seed: `vote-${T}`, revision: T });
  const modelQuery = (query, revision) => send({ type: "query", query, revision });
  for (let T = 1; T < 13; T++) {
    const [update, next] = await Promise.all([submit(T), pair(T)]);
    assert.equal(update.result.comparisons, T);
    assert.equal(next.revision, T);
    assert.ok(next.result.pair.length === 2);
    direct.add(...history[T - 1]);
    assert.deepEqual((await modelQuery("mean", T)).result, direct.posterior.mean);
    assert.deepEqual((await modelQuery("hyper", T)).result, direct.hyper);
    assert.deepEqual((await modelQuery("refits", T)).result, []);
  }
  assert.equal(jobs.length, 1);
  assert.deepEqual(jobs[0].comparisons, history.slice(0, 10));
  let applied = false;
  let answered = false;
  const boundary = submit(13).then(reply => { applied = true; return reply; });
  const next = pair(13).then(reply => { answered = true; return reply; });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(applied, false);
  assert.equal(answered, false);
  jobs[0].finish();
  assert.equal((await boundary).result.comparisons, 13);
  const restored = harness();
  await restored({ type: "init", pcs, strategy, options });
  await restored({ type: "comparisons", comparisons: history.slice(0, 13), revision: 13 });
  assert.deepEqual((await next).result,
    (await restored({ type: "query", query: "nextPair", seed: "vote-13", revision: 13 })).result);
  direct.add(...history[12]);
  assert.deepEqual((await modelQuery("mean", 13)).result, direct.posterior.mean);
  assert.deepEqual((await modelQuery("refits", 13)).result, [{ refitAt: 10, appliedAt: 13 }]);
});

test("worker restore and replacement match replay with overlapping refits", async () => {
  const comparisons = [...history, ...history.map(([a, b]) => [b, a, false])];
  const changed = [[1, 0, true], ...comparisons.slice(1)];
  const send = harness();
  const restore = harness();
  await send({ type: "init", pcs }); // The browser's default lag overlaps the first refits.
  await restore({ type: "init", pcs });
  const upload = (handle, history, revision) => handle({ type: "comparisons", comparisons: history, revision });
  const ask = (handle, query) => handle({ type: "query", query });
  const options = { evidence: "ep", refitLag: DEFAULT_REFIT_LAG };
  const replay = new GpModel(new GpSpace(pcs), options);
  for (const count of [10, 20, 28, 38, comparisons.length]) {
    const revision = replay.T;
    for (const comparison of comparisons.slice(revision, count)) replay.add(...comparison);
    assert.equal((await upload(send, comparisons.slice(0, count), count)).result.comparisons, count);
    assert.deepEqual((await ask(send, "hyper")).result, replay.hyper);
    assert.deepEqual((await ask(send, "refits")).result, replay.refitApplications);
  }
  assert.deepEqual(replay.refitApplications, [
    { refitAt: 10, appliedAt: 28 }, { refitAt: 20, appliedAt: 38 },
  ]);
  await upload(restore, comparisons, 1);
  assert.deepEqual((await ask(restore, "mean")).result, replay.posterior.mean);
  const directRestore = new GpModel(replay.space, options).restore(comparisons);
  assert.deepEqual(directRestore.posterior.a, replay.posterior.a);
  // Restore skips refits superseded by a later application; their diagnostics are omitted.
  assert.deepEqual(directRestore.refitApplications, replay.refitApplications.slice(-1));
  assert.ok(directRestore.evidenceFallbacks <= replay.evidenceFallbacks);
  await upload(send, changed, comparisons.length + 1);
  await upload(restore, changed, 2);
  const replacement = new GpModel(replay.space, options).restore(changed);
  assert.deepEqual((await ask(send, "mean")).result, replacement.posterior.mean);
  assert.deepEqual((await ask(restore, "mean")).result, replacement.posterior.mean);
});

test("raw finalist uses the mixed kernel through refit selection, restore and rule covariance", async () => {
  const raw = Float64Array.of(2, 4, 0, -1, 1, -2, -1, 2, -2, 0);
  const rawNames = ["Loudness, mean", "Pitch"];
  const strategy = "tt-b0.5-e0.15-cov+ep-raw";
  const options = { refit_lag: 3 };
  const init = { type: "init", pcs, raw, rawNames, strategy, options };
  let selections = 0;
  const send = harness(inputs => {
    const refitter = localRefitter(inputs);
    return { ...refitter, select(...args) { selections++; return refitter.select(...args); } };
  });
  const restore = harness();
  assert.equal((await send(init)).error, undefined);
  assert.equal((await restore(init)).error, undefined);
  const space = new GpSpace(pcs, pcs.length, undefined, { raw, rawNames });
  const model = new GpModel(space, { ...options, evidence: "ep", inputs: "pc10+raw" });
  for (const count of [5, 10, 13, history.length]) {
    for (const comparison of history.slice(model.T, count)) model.add(...comparison);
    assert.equal((await send({ type: "comparisons", comparisons: history.slice(0, count), revision: count })).error,
      undefined);
  }
  assert.equal(selections, 2);
  assert.equal((await restore({ type: "comparisons", comparisons: history, revision: 1 })).error, undefined);
  for (const handle of [send, restore]) {
    assert.deepEqual((await handle({ type: "query", query: "hyper" })).result, model.hyper);
    assert.deepEqual((await handle({ type: "query", query: "mean" })).result, model.posterior.mean);
  }
  const modelCov = model.posterior.covariance([0, 1, 2, 3, 4]);
  const viewCov = new PosteriorView(model).covariance();
  for (let i = 0; i < modelCov.length; i++) assert.ok(Math.abs(modelCov[i] - viewCov[i]) < 1e-12);
});

test("learned mix restores and applies overlapping refits with the same search chain", async () => {
  const raw = Float64Array.of(2, 4, 0, -1, 1, -2, -1, 2, -2, 0);
  const rawNames = ["Loudness, mean", "Pitch"];
  const strategy = "mix-bald50-modes50-w40+ep-rawmix";
  const space = new GpSpace(pcs, pcs.length, undefined, { raw, rawNames });
  const comparisons = [...history, ...history.map(([a, b, chose]) => [a, b, !chose])].slice(0, 39);
  const options = parseStrategy(strategy).modelOptions;
  const direct = new GpModel(space, options);
  const explicitZero = new GpModel(space, { ...options, refitLag: 0 });
  const lagged = new GpModel(space, { ...options, refitLag: DEFAULT_REFIT_LAG });
  for (const vote of comparisons) {
    for (const model of [direct, explicitZero, lagged]) model.add(...vote);
    assert.deepEqual(direct.hyper, explicitZero.hyper);
    assert.deepEqual(direct.posterior.mean, explicitZero.posterior.mean);
    assert.deepEqual(direct._lastSearch?.().searchState, lagged._lastSearch?.().searchState);
  }
  for (const [refitLag, expected] of [[0, direct], [DEFAULT_REFIT_LAG, lagged]]) {
    const restored = new GpModel(space, { ...options, refitLag }).restore(comparisons);
    assert.deepEqual(restored.hyper, expected.hyper);
    assert.deepEqual(restored.posterior.mean, expected.posterior.mean);
    const send = harness();
    assert.equal((await send({ type: "init", pcs, raw, rawNames, strategy, options: { refitLag } })).error, undefined);
    for (const [revision, votes] of [[1, comparisons.slice(0, 22)], [2, comparisons],
      [3, comparisons.map(([a, b, chose], i) => [a, b, i === 0 ? !chose : chose])]]) {
      const reference = new GpModel(space, { ...options, refitLag }).restore(votes);
      assert.equal((await send({ type: "comparisons", revision, comparisons: votes })).error, undefined);
      assert.deepEqual((await send({ type: "query", query: "hyper" })).result, reference.hyper);
      assert.deepEqual((await send({ type: "query", query: "mean" })).result, reference.posterior.mean);
      assert.deepEqual((await send({ type: "query", query: "refits" })).result, reference.refitApplications);
      const modelCov = reference.posterior.covariance([0, 1, 2, 3, 4]);
      const viewCov = new PosteriorView(reference).covariance();
      for (let i = 0; i < modelCov.length; i++) assert.ok(Math.abs(modelCov[i] - viewCov[i]) < 1e-12);
    }
  }
});

test("a failed refit leaves the committed revision readable and can be retried", async () => {
  let fail;
  let attempts = 0;
  const send = harness(inputs => {
    const local = localRefitter(inputs);
    return {
      select(comparisons) {
        attempts += 1;
        if (attempts === 1) return new Promise((resolve, reject) => { fail = reject; });
        return local.select(comparisons);
      },
      close() {},
    };
  });
  await send({ type: "init", pcs, options: { refitLag: 3 } });
  const submit = T => send({ type: "comparisons", comparisons: history.slice(0, T), revision: T });
  const query = (query, revision) => send({ type: "query", query, revision });
  await submit(12);
  const before = await query("mean", 12);
  const boundary = submit(13);
  await new Promise(resolve => setImmediate(resolve));
  fail(new Error("refit worker failed"));
  assert.match((await boundary).error, /refit worker failed/);
  assert.deepEqual((await query("mean", 12)).result, before.result);
  assert.deepEqual((await query("refits", 12)).result, []);
  assert.equal((await submit(13)).revision, 13);
  assert.deepEqual((await query("refits", 13)).result, [{ refitAt: 10, appliedAt: 13 }]);
  assert.equal(attempts, 2);
});

test("every acquisition rule respects blocked voices and rejected sentence pairs", async () => {
  for (const rule of ["random", "coverage", "bald", "maxvar", "ucb", "modes", "top-two-thompson"]) {
    const send = harness();
    const init = await send({ type: "init", pcs, strategy: { name: rule, model: "gp", rule } });
    assert.equal(init.error, undefined, rule);
    const query = {
      type: "query", query: "nextPair", seed: "session:1", history: [[0, 4]],
      trial: 1, blocked: [0, 4], rejected: [[1, 2], [2, 3]],
    };
    const reply = await send(query);
    assert.equal(reply.error, undefined, rule);
    assert.deepEqual([...reply.result.pair].sort(), [1, 3], rule);
    const exhausted = await send({ ...query, history: [[0, 4], [3, 1]] });
    assert.equal(exhausted.result, null, rule);
  }
});

test("blocks change exhaustion and partners without changing presented history", () => {
  const history = new History(4, [[0, 1], [2, 3], [3, 2]]);
  history.block(0);
  history.block(0);
  history.exclude(1, 2);
  assert.equal(history.count, 2);
  assert.deepEqual(history.pairs, [[0, 1], [2, 3], [3, 2]]);
  assert.deepEqual([...history.seen], [1, 1, 2, 2]);
  assert.deepEqual([...history.partners(1)], [0, 0, 0, 1]);
  assert.equal(history.exhausted, false);
  history.block(3);
  assert.equal(history.exhausted, true);
});

test("a post that throws does not stall later requests", async () => {
  let throwOnce = true;
  const replies = [];
  const handle = createGpMessageHandler(reply => {
    if (throwOnce) {
      throwOnce = false;
      throw new Error("clone failed");
    }
    replies.push(reply);
  }, localRefitter);
  await assert.rejects(handle({ id: 0, type: "init", pcs }), /clone failed/);
  await handle({ id: 1, type: "query", query: "hyper" });
  assert.equal(replies.at(-1).id, 1);
  assert.ok(replies.at(-1).result);
});

test("a fresh lag-0 history in the worker scores only the last refit", async () => {
  const comparisons = [...history, ...history.map(([a, b]) => [b, a, false])];
  let selections = 0;
  const send = harness(inputs => {
    const local = localRefitter(inputs);
    return { select(c) { selections += 1; return local.select(c); }, close() {} };
  });
  await send({ type: "init", pcs, options: { refitLag: 0 } });
  await send({ type: "comparisons", comparisons, revision: 1 });
  const replay = new GpModel(new GpSpace(pcs), { evidence: "ep" });
  for (const comparison of comparisons) replay.add(...comparison);
  assert.deepEqual((await send({ type: "query", query: "mean" })).result, replay.posterior.mean);
  assert.equal(selections, 0); // restore scores its one refit in place, as before the lag
});

test("without a Worker global the default refitter scores refits in place", async () => {
  assert.equal(typeof Worker, "undefined");
  const replies = [];
  const handle = createGpMessageHandler(reply => replies.push(reply)); // default refitter
  await handle({ id: 0, type: "init", pcs, options: { refitLag: 3 } });
  await handle({ id: 1, type: "comparisons", comparisons: history.slice(0, 14), revision: 14 });
  assert.equal(replies.at(-1).error, undefined);
  await handle({ id: 2, type: "query", query: "refits" });
  assert.deepEqual(replies.at(-1).result, [{ refitAt: 10, appliedAt: 13 }]);
});
