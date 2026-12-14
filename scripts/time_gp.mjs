// Time web/gp.mjs updates and refits at T = 50, 100, 200 and 400 comparisons.
//
//   node scripts/time_gp.mjs [data/explorer/voices.json]
//
// Pass --raw-compare after voices.json to compare pc10 and pc10+raw EP at T=100 and 200.
// Uses the real pool when the file exists, else a synthetic 857 × 10 pool shaped like it.
// Prints timings and memory only, never voice data.
import { existsSync, readFileSync } from "node:fs";
import { GpModel, GpSpace, makeRng } from "../web/gp.mjs";
import { poolFromVoices } from "../web/voices-model.mjs";

const voicesPath = process.argv[2] ?? "data/explorer/voices.json";
const methods = process.argv.slice(3); // optional evidence names to time a subset
const rawCompare = methods.includes("--raw-compare");
const SIZES = rawCompare ? [100, 200] : [50, 100, 200, 400];
const rng = makeRng("time-gp");
let pcs;
let n;
let d = 10;
let source;
let rawInputs;
if (existsSync(voicesPath)) {
  const pool = poolFromVoices(JSON.parse(readFileSync(voicesPath, "utf8")));
  ({ pcs, n, d } = pool);
  if (rawCompare) rawInputs = pool;
  source = `real pool (${voicesPath})`;
} else {
  if (rawCompare) throw new Error("--raw-compare requires voices.json");
  n = 857;
  const shares = [0.23, 0.11, 0.07, 0.07, 0.05, 0.04, 0.035, 0.03, 0.025, 0.02];
  pcs = new Float64Array(n * d);
  for (let i = 0; i < n; i++) for (let k = 0; k < d; k++) pcs[i * d + k] = rng.normal() * Math.sqrt(shares[k] * 88);
  source = "synthetic 857 × 10 pool (voices.json not found)";
}

const now = () => performance.now();
const ms = value => `${value.toFixed(value < 10 ? 2 : 0)} ms`;
const median = values => [...values].sort((a, b) => a - b)[values.length >> 1];
const MB = bytes => `${(bytes / 2 ** 20).toFixed(2)} MB`;

let started = now();
const space = new GpSpace(pcs, n, d, rawInputs);
console.log(`${source}: n = ${n}. Space (centering + median distance): ${ms(now() - started)}.`);

// A taste on the first and third components, plus a bump, with probit noise.
const taste = Array.from({ length: n }, (_, i) => pcs[i * d] / 2 - pcs[i * d + 2] / 3
  + 1.5 * Math.exp(-0.5 * ((pcs[i * d + 1] - 1) ** 2 + pcs[i * d + 3] ** 2)));
const comparisons = [];
for (let t = 0; t <= Math.max(...SIZES); t++) {
  const i = Math.floor(rng.uniform() * n);
  const j = (i + 1 + Math.floor(rng.uniform() * (n - 1))) % n;
  comparisons.push([i, j, taste[i] - taste[j] + rng.normal() > 0]);
}

const ep = { lapse: 0.04, evidence: "ep" };
const configurations = rawCompare ? [ep, { ...ep, inputs: "pc10+raw" }]
  : [{ lapse: 0.04, evidence: "fisher" }, { lapse: "fit", evidence: "hessian" }, ep];
for (const options of configurations) {
  if (!rawCompare && methods.length && !methods.includes(options.evidence)) continue;
  console.log(`\ninputs ${options.inputs ?? "pc10"}, lapse ${options.lapse}, evidence ${options.evidence}`);
  console.log("T | update | refit (candidates: kernel / mode / evidence / posterior) | V for pair variances | "
    + `${n - 1} pair variances | 50-voice covariance + 100 draws | compared voices | KA + V memory`);
  if (options.evidence === "ep") console.log("EP breakdown below each row: prior support / sequential sites / sweep rebuild.");
  for (const T of SIZES) {
    const model = new GpModel(space, options);
    // Refits depend on comparisons alone. Load the prefix without timing earlier refits.
    for (const comparison of comparisons.slice(0, T)) model._record(...comparison);
    const refits = [];
    const repeats = T >= 200 && (options.lapse === "fit" || options.evidence === "ep") ? 1 : 3;
    for (let repeat = 0; repeat < repeats; repeat++) {
      started = now();
      model.refit();
      refits.push({ total: now() - started, timing: model.lastRefit.timing });
    }
    refits.sort((a, b) => a.total - b.total);
    const { total, timing } = refits[refits.length >> 1];
    const candidates = model.lastRefit.candidates;
    const updates = [];
    for (let repeat = 0; repeat < 5; repeat++) {
      started = now();
      model._posterior(model.posterior.a, "fisher");
      updates.push(now() - started);
    }
    // One real add (T + 1 is never a refit point here): the column append plus the posterior.
    started = now();
    model.add(...comparisons[T]);
    const add = now() - started;
    started = now();
    void model.posterior.V;
    const factor = now() - started;
    const leader = model.posterior.mean.indexOf(Math.max(...model.posterior.mean));
    const others = Array.from({ length: n }, (_, i) => i).filter(i => i !== leader);
    started = now();
    model.posterior.pairVariance(others.map(() => leader), others);
    const pairs = now() - started;
    const subset = others.slice(0, 50);
    started = now();
    model.posterior.draws(subset, 100, makeRng(T));
    const draws = now() - started;
    const compared = new Set([...model.first, ...model.second]).size;
    const bytes = model.KA.byteLength + model.posterior.V.byteLength;
    const parts = ["kernel", "mode", "evidence", "posterior"].map(name => ms(timing[name])).join(" / ");
    console.log(`${T} | ${ms(median(updates))} (add ${ms(add)}) | ${ms(total)} (${candidates.length}: ${parts}) | `
      + `${ms(factor)} | ${ms(pairs)} | ${ms(draws)} | ${compared} | ${MB(bytes)}`);
    if (options.evidence === "ep") {
      const parts = ["epBasis", "epSites", "epRebuild"].map(name => ms(timing[name])).join(" / ");
      const sweeps = candidates.reduce((sum, c) => sum + c.epSweeps, 0);
      const fallbacks = candidates.filter(c => c.fellBack).length;
      console.log(`    EP: ${parts} (${sweeps} sweeps, rank ${candidates[0].rank}, ${fallbacks} fallbacks)`);
    }
  }
}

const memory = process.memoryUsage();
console.log(`\nprocess: heap ${MB(memory.heapUsed)}, array buffers ${MB(memory.arrayBuffers)}`);
console.log(`Inputs held by the space: ${MB(space.x.byteLength + space.squared.byteLength
  + (space.rawBlock ? space.rawBlock.x.byteLength + space.rawBlock.squared.byteLength : 0))} `
  + "(no n × n kernel matrices are cached).");
