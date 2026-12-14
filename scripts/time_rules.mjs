// Time web/acquire.mjs pair picks for the three finalists at T = 50, 200 and 400 comparisons,
// directly in Node and through the worker protocol (worker_threads running web/gp-worker.mjs's
// handler, with structured-clone messaging as in a browser Worker).
//
//   node scripts/time_rules.mjs [data/explorer/voices.json]
//
// Uses the real pool when the file exists, else a synthetic 857 × 10 pool shaped like it.
// Prints timings only, never voice data. Wall-clock milliseconds.
//
// Per T: "cold" is the first pick on a new posterior (it builds the n × n covariance; the prior
// Cholesky is cached, as it is between refits that keep the kernel), "warm" picks reuse the
// covariance. The prior Cholesky (rebuilt only when a refit changes the kernel) is timed on its
// own. Model updates and refits are the GP port's cost, reported separately.
import { existsSync, readFileSync } from "node:fs";
import { Worker } from "node:worker_threads";
import {
  FINALISTS, PosteriorView, RootCache, choosePair, parseStrategy, randomSource,
} from "../web/acquire.mjs";
import { PoolGeometry } from "../web/geometry.mjs";
import { GpModel, GpSpace, makeRng } from "../web/gp.mjs";
import { shortlists } from "../web/shortlist.mjs";
import { poolFromVoices } from "../web/voices-model.mjs";

const voicesPath = process.argv[2] ?? "data/explorer/voices.json";
const SIZES = [50, 200, 400];
const WARM = 7;
const rng = makeRng("time-rules");
let pcs;
let n;
let d = 10;
let source;
if (existsSync(voicesPath)) {
  ({ pcs, n, d } = poolFromVoices(JSON.parse(readFileSync(voicesPath, "utf8"))));
  source = "real pool";
} else {
  n = 857;
  const shares = [0.23, 0.11, 0.07, 0.07, 0.05, 0.04, 0.035, 0.03, 0.025, 0.02];
  pcs = new Float64Array(n * d);
  for (let i = 0; i < n; i++) for (let k = 0; k < d; k++) pcs[i * d + k] = rng.normal() * Math.sqrt(shares[k] * 88);
  source = "synthetic pool (voices.json not found)";
}

const now = () => performance.now();
const median = values => [...values].sort((a, b) => a - b)[values.length >> 1];
const ms = value => `${value.toFixed(value < 10 ? 1 : 0)} ms`;

// Distinct random pairs, answered by a taste on two components plus a bump, with probit noise.
const taste = Array.from({ length: n }, (_, i) => pcs[i * d] / 2 - pcs[i * d + 2] / 3
  + 1.5 * Math.exp(-0.5 * ((pcs[i * d + 1] - 1) ** 2 + pcs[i * d + 3] ** 2)));
const comparisons = [];
const used = new Set();
while (comparisons.length < Math.max(...SIZES)) {
  const i = Math.floor(rng.uniform() * n);
  const j = (i + 1 + Math.floor(rng.uniform() * (n - 1))) % n;
  const key = Math.min(i, j) * n + Math.max(i, j);
  if (used.has(key)) continue;
  used.add(key);
  comparisons.push([i, j, taste[i] - taste[j] + rng.normal() > 0]);
}
const historyAt = T => comparisons.slice(0, T).map(([a, b]) => [a, b]);

// ---- through the worker protocol, one thread per finalist (timed first, then printed last)

const workerSource = `
  import { parentPort } from "node:worker_threads";
  import { createGpMessageHandler } from ${JSON.stringify(new URL("../web/gp-worker.mjs", import.meta.url).href)};
  const handle = createGpMessageHandler((reply, transfer) => parentPort.postMessage(reply, transfer));
  parentPort.on("message", handle);
`;

async function viaWorker(name) {
  const thread = new Worker(new URL(`data:text/javascript,${encodeURIComponent(workerSource)}`));
  const waiting = new Map();
  let id = 0;
  thread.on("message", reply => {
    waiting.get(reply.id)(reply);
    waiting.delete(reply.id);
  });
  const ask = async message => {
    const t0 = now();
    const reply = await new Promise(resolve => {
      const key = id++;
      waiting.set(key, resolve);
      thread.postMessage({ ...message, id: key });
    });
    if (reply.error) throw new Error(reply.error);
    return [now() - t0, reply.result];
  };
  const rows = [];
  const [init] = await ask({ type: "init", pcs, n, d, strategy: name, revision: 0 });
  for (const [k, T] of SIZES.entries()) {
    const revision = k + 1;
    const [update] = await ask({ type: "comparisons", comparisons: comparisons.slice(0, T), revision });
    const history = historyAt(T);
    const [first] = await ask({ type: "query", query: "nextPair", seed: `${T}:cold`, history, revision });
    const warm = [];
    for (let s = 0; s < WARM; s++) {
      warm.push((await ask({ type: "query", query: "nextPair", seed: `${T}:${s}`, history, revision }))[0]);
    }
    const [list] = await ask({ type: "query", query: "shortlist", revision });
    rows.push({ name, T, init, update, first, warm: median(warm), max: Math.max(...warm), list });
  }
  await thread.terminate();
  return rows;
}

// The threads run side by side while this thread waits, so replies are timed as they arrive.
const workers = await Promise.all(Object.keys(FINALISTS).map(viaWorker));

// ---- directly in Node

const space = new GpSpace(pcs, n, d);
let started = now();
const geometry = new PoolGeometry(pcs, n, d);
console.log(`${source}: n = ${n}, ${n * (n - 1) / 2} pairs. Pool geometry (distances + median): ${ms(now() - started)}.`);

const RULES = {
  bald: { name: "bald", rule: "bald", epsilon: 0 },
  "maxvar f0.3 b2": { name: "maxvar", rule: "maxvar", epsilon: 0, rule_options: { maxvar: { top_fraction: 0.3, beta: 2 } } },
  "modes (64 draws)": { name: "modes", rule: "modes", epsilon: 0 },
  "top-two b0.5": { name: "top-two", rule: "top-two-thompson", epsilon: 0 },
  coverage: { name: "coverage", rule: "coverage", epsilon: 0 },
  random: { name: "random", rule: "random", epsilon: 0 },
};

function timePicks(model, roots, strategy, history, trial) {
  const view = new PosteriorView(model, roots);
  let t0 = now();
  const first = choosePair({ strategy, view, history, trial, geometry, random: randomSource(view, makeRng("cold")) });
  const cold = now() - t0;
  const warm = [];
  const vias = new Set([first.via]);
  for (let s = 0; s < WARM; s++) {
    t0 = now();
    const pick = choosePair({ strategy, view, history, trial, geometry, random: randomSource(view, makeRng(s)) });
    warm.push(now() - t0);
    vias.add(pick.via);
  }
  return { cold, warm: median(warm), max: Math.max(...warm), vias: [...vias].join(", ") };
}

const model = new GpModel(space, { evidence: "ep" });
let T0 = 0;
for (const T of SIZES) {
  started = now();
  for (const comparison of comparisons.slice(T0, T)) model.add(...comparison);
  const update = now() - started;
  T0 = T;
  const roots = new RootCache();
  const probe = new PosteriorView(model, roots);
  started = now();
  void model.posterior.V;
  const factor = now() - started;
  started = now();
  probe.covariance();
  const covariance = now() - started;
  started = now();
  probe.priorRoot();
  const root = now() - started;
  started = now();
  probe.draws(makeRng("one"), 64);
  const draws = now() - started;
  started = now();
  shortlists(model.posterior.mean, geometry, space.medianDistance);
  const lists = now() - started;
  console.log(`\nT = ${T} (model updates and refits to here: ${ms(update)}, GP port). Posterior factor V ${ms(factor)}, `
    + `covariance K − VᵀV ${ms(covariance)}, prior Cholesky ${ms(root)}, 64 joint draws ${ms(draws)}, `
    + `four shortlists ${ms(lists)}${T === SIZES[0] ? " (first call builds the kNN lists)" : ""}.`);
  console.log("rule or strategy                 | cold pick | warm median | warm max | sub-rules seen");
  model.posterior._V = null;   // the cold picks below rebuild V as a fresh posterior would
  for (const [label, config] of [...Object.entries(RULES), ...Object.keys(FINALISTS).map(name => [name, name])]) {
    model.posterior._V = null;
    const result = timePicks(model, roots, parseStrategy(config), historyAt(T), T);
    console.log(`${label.padEnd(32)} | ${ms(result.cold).padStart(9)} | ${ms(result.warm).padStart(11)} | `
      + `${ms(result.max).padStart(8)} | ${result.vias}`);
  }
}

console.log("\nWorker protocol (worker_threads, structured clone), round trip per message; the three threads ran "
  + "at the same time. The first nextPair after an update builds the covariance (and the prior Cholesky if the "
  + "kernel changed). Comparisons messages include the GP port's refits.");
console.log("strategy                         | T   | comparisons msg | first nextPair | warm nextPair (median, max) | shortlist");
for (const rows of workers) {
  for (const row of rows) {
    console.log(`${row.name.padEnd(32)} | ${String(row.T).padEnd(3)} | ${ms(row.update).padStart(15)} | `
      + `${ms(row.first).padStart(14)} | ${`${ms(row.warm)}, ${ms(row.max)}`.padStart(27)} | ${ms(row.list).padStart(9)}`
      + `${row.T === SIZES[0] ? `   (init ${ms(row.init)})` : ""}`);
  }
}
