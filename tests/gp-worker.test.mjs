import assert from "node:assert/strict";
import { test } from "node:test";
import { GpModel, GpSpace, makeRng } from "../web/gp.mjs";
import { GpClient } from "../web/gp-client.mjs";
import { createGpMessageHandler } from "../web/gp-worker.mjs";

const pcs = [[2.6, 0.5], [-0.7, -0.1], [-0.1, -0.8], [0.3, -1.4], [-0.4, 1]];
const history = "04 13 24 01 14 24 01 13 14 04 34 24 14 04 01 01 03 02 04 14 20 42"
  .split(" ").map(([a, b]) => [+a, +b, true]);

function harness() {
  let reply;
  let id = 0;
  const handle = createGpMessageHandler((result, transfer) => {
    // Exercise worker transfer semantics, including detachment of buffers.
    reply = structuredClone(result, { transfer });
  });
  return message => {
    handle({ ...message, id });
    assert.equal(reply.id, id++);
    return reply;
  };
}

test("GP worker serves revision-tagged queries through init, append and history replacement", () => {
  const send = harness();
  assert.match(send({ type: "query", query: "mean" }).error, /initialize/);
  assert.deepEqual(send({ type: "init", pcs, revision: 4 }), { id: 1, revision: 4, result: { comparisons: 0 } });
  const direct = new GpModel(new GpSpace(pcs), { evidence: "ep" });
  assert.deepEqual(send({ type: "query", query: "mean" }).result, direct.posterior.mean);
  assert.equal(send({ type: "comparisons", comparisons: history.slice(0, 17), revision: 5 }).result.comparisons, 17);
  const early = send({ type: "query", query: "mean", revision: 5 });
  assert.equal(early.revision, 5);
  assert.equal(send({ type: "comparisons", comparisons: history, revision: 8 }).result.comparisons, history.length);
  for (const comparison of history) direct.add(...comparison);

  const query = (name, args = {}) => {
    const { revision, result, error } = send({ type: "query", query: name, revision: 8, ...args });
    assert.equal(error, undefined);
    assert.equal(revision, 8);
    return result;
  };
  const mean = query("mean");
  assert.deepEqual(mean, direct.posterior.mean);
  mean[0] = 99;
  assert.deepEqual(query("mean"), direct.posterior.mean);
  assert.deepEqual(query("pairVariance", { pairs: [[0, 1], [1, 3], [4, 4]] }),
    direct.posterior.pairVariance([0, 1, 4], [1, 3, 4]));
  assert.deepEqual(query("covariance", { index: Uint32Array.of(4, 1, 0) }), direct.posterior.covariance([4, 1, 0]));
  assert.deepEqual(query("draws", { index: [0, 1, 0], count: 3, seed: "seed" }),
    direct.posterior.draws([0, 1, 0], 3, makeRng("seed")));
  assert.deepEqual(query("hyper"), direct.hyper);

  const mismatch = send({ type: "query", query: "mean", revision: 5 });
  assert.equal(mismatch.revision, 8);
  assert.match(mismatch.error, /unavailable/);
  assert.match(send({ type: "comparisons", comparisons: history, revision: 7 }).error, /stale/);
  assert.match(send({ type: "comparisons", comparisons: [], revision: 8 }).error, /already in use/);
  assert.equal(send({ type: "comparisons", comparisons: history, revision: 8 }).result.comparisons, history.length);
  assert.match(send({ type: "comparisons", comparisons: [...history, [0, 0, true]], revision: 9 }).error, /different/);
  assert.match(send({ type: "query", query: "covariance", index: [5] }).error, /voice index/);
  assert.match(send({ type: "query", query: "pairVariance", pairs: [[0]] }).error, /two voice indices/);
  assert.deepEqual(query("mean"), direct.posterior.mean);

  const revised = [[4, 1, false], ...history.slice(0, 8)];
  assert.equal(send({ type: "comparisons", comparisons: revised, revision: 9 }).result.comparisons, revised.length);
  const replay = new GpModel(new GpSpace(pcs), { evidence: "ep" }).restore(revised);
  assert.deepEqual(send({ type: "query", query: "mean", revision: 9 }).result, replay.posterior.mean);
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
