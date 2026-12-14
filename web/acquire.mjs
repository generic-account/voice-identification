// Pair picking over a GP posterior: a port of the rules in bench/strategies.py that the three
// round-2 finalists use (bench/configs/round2-tune4-upgrades.json, names ending "+ep"):
//
//   mv-f0.3-b2+ep              maxvar (top_fraction 0.3, beta 2), epsilon 0.15, random pairs
//   mix-bald50-modes50-w40+ep  BALD for 40 trials, then BALD or modes 50/50, epsilon 0.15
//   tt-b0.5-e0.15-cov+ep       top-two Thompson (beta 0.5), epsilon 0.15, coverage pairs
//
// Ported: Selector.next_pair without schedules; best_pair for BALD (lapse-aware, with the same
// bound and EXACT_POOL pruning); maxvar_pair, ucb_pair, modes_pair with outside_pair,
// top_two_pair with challenger, coverage_pair, random_pair; epsilon with epsilon_decay; mix
// weights and warmup. Not ported: EUBO, thompson, thompson-vs-best, maxinfo, schedules and the
// archived pilot ("legacy") behaviour.
//
// Randomness. Every rule is deterministic given a source with these methods:
//   uniform()                   a number in [0, 1), where Python calls rng.random()
//   draw(temperature)           a joint posterior draw over all voices (Selector.draw)
//   draws(count, temperature)   optional: the same as `count` calls of draw(), done together
// randomSource(view, rng) builds one from a seeded generator (makeRng in gp.mjs: mulberry32 for
// uniforms, the polar method for normals), drawing by Matheron's rule like Posterior.sample.
// Calls happen in the same order as in Python, so a recorded Python stream replays exactly
// (tests/acquire.test.mjs). Two things cannot match numpy's stream: random_pair (numpy's
// choice(n, 2, replace=False) works on raw integers, so randomPair here uses its own two
// uniforms) and the normals behind each draw (the generators differ).
//
// Cost on 857 voices: the n × n posterior covariance is O(n²·T) (about 0.1–0.3 s at T = 400)
// and the prior Cholesky O(n³) (about 0.2 s). Both are cached: the covariance per posterior
// (PosteriorView), the prior root per kernel setting (RootCache). With them, a BALD pick over
// all 366,796 pairs takes about 20–60 ms, maxvar 1–5 ms, 64 modes draws 60–100 ms.
import { LinAlgError, MODEL_LAPSE, choSolve, makeRng, ndtr } from "./gp.mjs";

export const BALD_C = Math.sqrt(Math.PI * Math.log(2) / 2);
export const RETRIES = 20;
export const EXACT_POOL = 2000;
export const BOUND_SLACK = 1e-3;
export const EXPLORE = Object.freeze(["random", "coverage"]);
export const DEFAULT_WARMUP = 40;

// Knob defaults, as KNOBS in bench/strategies.py, for the ported rules.
export const KNOBS = Object.freeze({
  "top-two-thompson": Object.freeze({ beta: 0.5, temperature: 1.0 }),
  ucb: Object.freeze({ beta: 2.0 }),
  maxvar: Object.freeze({ top_fraction: 1.0, beta: 2.0 }),
  modes: Object.freeze({ draws: 64, radius: 1.0, recent: 10, beta: 2.0 }),
});
const PAIR_RULES = new Set(["random", "coverage", "bald", "top-two-thompson", "ucb", "maxvar", "modes"]);

export const FINALISTS = Object.freeze({
  "mv-f0.3-b2+ep": Object.freeze({
    name: "mv-f0.3-b2+ep", model: "gp", rule: "maxvar", epsilon: 0.15,
    rule_options: { maxvar: { top_fraction: 0.3, beta: 2.0 } }, model_options: { evidence: "ep" },
  }),
  "mv-f0.3-b2+ep-raw": Object.freeze({
    name: "mv-f0.3-b2+ep-raw", model: "gp", rule: "maxvar", epsilon: 0.15,
    rule_options: { maxvar: { top_fraction: 0.3, beta: 2.0 } }, model_options: { evidence: "ep", inputs: "pc10+raw" },
  }),
  "mix-bald50-modes50-w40+ep": Object.freeze({
    name: "mix-bald50-modes50-w40+ep", model: "gp", rule: "mix", epsilon: 0.15,
    rule_options: { warmup: 40, mix: { bald: 0.5, modes: 0.5 } }, model_options: { evidence: "ep" },
  }),
  "mix-bald50-modes50-w40+ep-raw": Object.freeze({
    name: "mix-bald50-modes50-w40+ep-raw", model: "gp", rule: "mix", epsilon: 0.15,
    rule_options: { warmup: 40, mix: { bald: 0.5, modes: 0.5 } }, model_options: { evidence: "ep", inputs: "pc10+raw" },
  }),
  "mix-bald50-modes50-w40+ep-rawmix": Object.freeze({
    name: "mix-bald50-modes50-w40+ep-rawmix", model: "gp", rule: "mix", epsilon: 0.15,
    rule_options: { warmup: 40, mix: { bald: 0.5, modes: 0.5 } },
    model_options: { evidence: "ep", inputs: "pc10+raw", learn_mix: true },
  }),
  "tt-b0.5-e0.15-cov+ep": Object.freeze({
    name: "tt-b0.5-e0.15-cov+ep", model: "gp", rule: "top-two-thompson", epsilon: 0.15,
    rule_options: { explore: "coverage", "top-two-thompson": { beta: 0.5 } }, model_options: { evidence: "ep" },
  }),
  "tt-b0.5-e0.15-cov+ep-raw": Object.freeze({
    name: "tt-b0.5-e0.15-cov+ep-raw", model: "gp", rule: "top-two-thompson", epsilon: 0.15,
    rule_options: { explore: "coverage", "top-two-thompson": { beta: 0.5 } }, model_options: { evidence: "ep", inputs: "pc10+raw" },
  }),
});

// ---- strategy configs ---------------------------------------------------------------------------

const isNumber = value => typeof value === "number" && Number.isFinite(value);

function checkKeys(object, allowed, label) {
  if (object === null || typeof object !== "object" || Array.isArray(object)) throw new TypeError(`${label} must be an object`);
  const unknown = Object.keys(object).filter(key => !allowed.has(key));
  if (unknown.length) throw new Error(`unknown ${label} keys: ${unknown.sort().join(", ")}`);
}

const KNOB_CHECKS = {
  beta: [value => isNumber(value) && value >= 0, "a nonnegative number"],
  temperature: [value => isNumber(value) && value > 0, "a positive number"],
  top_fraction: [value => isNumber(value) && value > 0 && value <= 1, "a number in (0, 1]"],
  draws: [value => Number.isSafeInteger(value) && value >= 2, "an integer ≥ 2"],
  radius: [value => isNumber(value) && value > 0, "a positive number"],
  recent: [value => Number.isSafeInteger(value) && value >= 0, "an integer ≥ 0"],
};

// A strategy config (Python's Strategy fields, or a FINALISTS name) checked and with defaults
// filled in: { name, rule, epsilon, warmup, explore, decay, mixRules, mixCdf, knobs, modelOptions }.
export function parseStrategy(config) {
  if (typeof config === "string") {
    if (!(config in FINALISTS)) throw new Error(`unknown strategy ${config}`);
    config = FINALISTS[config];
  }
  checkKeys(config, new Set(["name", "model", "rule", "epsilon", "warmup", "model_options", "rule_options"]), "strategy");
  const { name, model = "gp", rule, epsilon = 0.15, model_options: modelOptions = {}, rule_options: options = {} } = config;
  if (typeof name !== "string" || !name) throw new Error("strategy name must be a nonempty string");
  if (model !== "gp") throw new Error("only the gp model family is ported");
  if (!PAIR_RULES.has(rule) && rule !== "mix") throw new Error(`rule ${rule} is not ported`);
  if (!isNumber(epsilon) || epsilon < 0 || epsilon > 1) throw new Error("epsilon must be between 0 and 1");
  checkKeys(options, new Set(["warmup", "mix", "explore", "epsilon_decay", ...Object.keys(KNOBS)]), "rule_options");
  const field = config.warmup ?? DEFAULT_WARMUP;
  if ("warmup" in options && field !== DEFAULT_WARMUP) throw new Error("set warmup either as a field or in rule_options, not both");
  const warmup = options.warmup ?? field;
  if (!Number.isSafeInteger(warmup) || warmup < 0) throw new Error("warmup must be a nonnegative integer");
  const explore = options.explore ?? "random";
  if (!EXPLORE.includes(explore)) throw new Error(`explore must be one of ${EXPLORE.join(", ")}`);
  const decay = options.epsilon_decay ?? 1;
  if (!isNumber(decay) || decay <= 0 || decay > 1) throw new Error("epsilon_decay must be in (0, 1]");
  let mixRules = null;
  let mixCdf = null;
  if (rule === "mix") {
    checkKeys(options.mix, PAIR_RULES, "mix");
    mixRules = Object.keys(options.mix).sort();
    const weights = mixRules.map(key => options.mix[key]);
    if (!weights.length || !weights.every(weight => isNumber(weight) && weight > 0)) {
      throw new Error("mix weights must be positive numbers");
    }
    // As Selector (weights / sum) then Generator.choice (cumsum, divided by its last entry).
    let total = 0;
    for (const weight of weights) total += weight;
    let running = 0;
    mixCdf = weights.map(weight => (running += weight / total));
    const last = mixCdf[mixCdf.length - 1];
    mixCdf = mixCdf.map(value => value / last);
  } else if ("mix" in options) {
    throw new Error(`mix weights are set but strategy ${name} never uses the mix rule`);
  }
  const knobs = {};
  for (const [key, defaults] of Object.entries(KNOBS)) {
    const given = options[key] ?? {};
    checkKeys(given, new Set(Object.keys(defaults)), `${key} option`);
    for (const [knob, value] of Object.entries(given)) {
      const [check, text] = KNOB_CHECKS[knob];
      if (!check(value)) throw new Error(`${key} option ${knob} must be ${text}, got ${value}`);
    }
    knobs[key] = { ...defaults, ...given };
  }
  if (knobs["top-two-thompson"].beta > 1) throw new Error("top-two-thompson beta must be a number from 0 to 1");
  return { name, rule, epsilon, warmup, explore, decay, mixRules, mixCdf, knobs, modelOptions: { ...modelOptions } };
}

// ---- BALD -----------------------------------------------------------------------------------------

const LN2 = Math.log(2);

function entr(x) {
  if (Number.isNaN(x)) return x;
  if (x > 0) return -x * Math.log(x);
  return x === 0 ? 0 : -Infinity;
}

export function binaryEntropy(p) {
  return (entr(p) + entr(1 - p)) / LN2;
}

// Answer-entropy floor and curvature-matched width for a lapse (lapse_shape).
export function lapseShape(lapse) {
  const floor = binaryEntropy(lapse / 2);
  return [floor, BALD_C * BALD_C * (1 - floor) / ((1 - lapse) * (1 - lapse))];
}

// Expected information from one answer, in bits, for a difference with mean m and variance v
// (bald in bench/strategies.py; shape from lapseShape(lapse) when lapse > 0).
export function bald(m, v, lapse, shape = lapse ? lapseShape(lapse) : null) {
  if (!lapse) {
    const p = ndtr(m / Math.sqrt(1 + v));
    const c2 = BALD_C * BALD_C;
    const expected = BALD_C / Math.sqrt(v + c2) * Math.exp(-m * m / (2 * (v + c2)));
    return binaryEntropy(p) - expected;
  }
  const [floor, c2] = shape;
  const p = lapse / 2 + (1 - lapse) * ndtr(m / Math.sqrt(1 + v));
  const expected = floor + (1 - floor) * Math.sqrt(c2 / (v + c2)) * Math.exp(-m * m / (2 * (v + c2)));
  return binaryEntropy(p) - expected;
}

// Upper bound on bald over m (bald_bound; Houlsby's value at m = 0 when lapse is 0).
export function baldBound(v, lapse, shape = lapse ? lapseShape(lapse) : null) {
  if (!lapse) return 1 - BALD_C / Math.sqrt(v + BALD_C * BALD_C);
  const [floor, c2] = shape;
  return 1 - floor - (1 - floor) * Math.sqrt(c2 / (v + c2)) + BOUND_SLACK;
}

// The k-th largest value (k ≥ 1) of a Float64Array, by quickselect on a copy.
export function kthLargest(values, k) {
  const a = Float64Array.from(values);
  let low = 0;
  let high = a.length - 1;
  const target = k - 1;
  while (low < high) {
    const pivot = a[(low + high) >> 1];
    let i = low;
    let j = high;
    while (i <= j) {
      while (a[i] > pivot) i++;
      while (a[j] < pivot) j--;
      if (i <= j) {
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
        i++;
        j--;
      }
    }
    if (target <= j) high = j;
    else if (target >= i) low = i;
    else break;
  }
  return a[target];
}

// ---- posterior view -------------------------------------------------------------------------------

// Prior Cholesky factors by kernel setting, shared across posteriors (Model.prior_root keeps
// one per member). `limit` settings are kept, most recent first.
export class RootCache {
  constructor(limit = 2) {
    this.limit = limit;
    this.entries = new Map();
  }

  get(key, build) {
    if (this.entries.has(key)) {
      const value = this.entries.get(key);
      this.entries.delete(key);
      this.entries.set(key, value);
      return value;
    }
    const value = build();
    this.entries.set(key, value);
    while (this.entries.size > this.limit) this.entries.delete(this.entries.keys().next().value);
    return value;
  }
}

// One posterior seen by the rules: { posterior, space, w, hyper } from a GpModel. Builds the
// full posterior covariance once, and the prior root once per kernel setting.
export class PosteriorView {
  constructor({ posterior, space, w, hyper }, roots = new RootCache()) {
    this.posterior = posterior;
    this.space = space;
    this.w = w;
    this.hyper = hyper;
    this.roots = roots;
    this.n = space.n;
    this.mean = posterior.mean;
    this.lapse = posterior.lapse ?? MODEL_LAPSE;
    this.T = posterior.T;
    this._covariance = null;
    this._diag = null;
    this._pairVariance = null;
  }

  // Prior covariance K into the lower triangle of C (row-major n × n), entry by entry exactly as
  // GpSpace.kernelEntry computes it, with the inner product shared by distance and linear part.
  _kernelLower(C) {
    const { n, space, w } = this;
    if (w.split !== undefined) {
      for (let i = 0; i < n; i++) {
        for (let j = 0; j <= i; j++) C[i * n + j] = space.kernelEntry(i, j, w);
      }
      return;
    }
    const { x, squared, trace, d } = space;
    const lengthDistance = w.length * space.medianDistance;
    for (let i = 0; i < n; i++) {
      const xi = i * d;
      const ri = i * n;
      for (let j = 0; j <= i; j++) {
        const xj = j * d;
        let product = 0;
        for (let k = 0; k < d; k++) product += x[xi + k] * x[xj + k];
        const distance = Math.sqrt(Math.max(squared[i] + squared[j] - 2 * product, 0));
        const linear = trace === 0 ? 0 : product / trace * n;
        C[ri + j] = w.scale2 * space.unitFrom(distance, linear, i === j, w, lengthDistance);
      }
    }
  }

  // K − VᵀV over all voices, row-major n × n (Posterior.covariance). O(n²·T): two rows
  // against four columns at a time, each entry summed over t in order.
  covariance() {
    if (this._covariance) return this._covariance;
    const { n, T } = this;
    const C = new Float64Array(n * n);
    this._kernelLower(C);
    if (T) {
      const V = this.posterior.V;
      for (let i = 0; i < n; i += 2) {
        const a0 = i * T;
        const a1 = a0 + T;
        const second = i + 1 < n;
        const c0 = i * n;
        const c1 = c0 + n;
        let j = 0;
        if (second) {
          for (; j + 3 < i; j += 4) {
            const b0 = j * T;
            const b1 = b0 + T;
            const b2 = b1 + T;
            const b3 = b2 + T;
            let s00 = 0;
            let s01 = 0;
            let s02 = 0;
            let s03 = 0;
            let s10 = 0;
            let s11 = 0;
            let s12 = 0;
            let s13 = 0;
            for (let t = 0; t < T; t++) {
              const x0 = V[a0 + t];
              const x1 = V[a1 + t];
              const y0 = V[b0 + t];
              const y1 = V[b1 + t];
              const y2 = V[b2 + t];
              const y3 = V[b3 + t];
              s00 += x0 * y0;
              s01 += x0 * y1;
              s02 += x0 * y2;
              s03 += x0 * y3;
              s10 += x1 * y0;
              s11 += x1 * y1;
              s12 += x1 * y2;
              s13 += x1 * y3;
            }
            C[c0 + j] -= s00;
            C[c0 + j + 1] -= s01;
            C[c0 + j + 2] -= s02;
            C[c0 + j + 3] -= s03;
            C[c1 + j] -= s10;
            C[c1 + j + 1] -= s11;
            C[c1 + j + 2] -= s12;
            C[c1 + j + 3] -= s13;
          }
        }
        const rows = second ? [[a0, c0, i], [a1, c1, i + 1]] : [[a0, c0, i]];
        for (const [a, c, last] of rows) {
          for (let k = j; k <= last; k++) {
            const b = k * T;
            let s = 0;
            for (let t = 0; t < T; t++) s += V[a + t] * V[b + t];
            C[c + k] -= s;
          }
        }
      }
    }
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) C[i * n + j] = C[j * n + i];
    this._covariance = C;
    return C;
  }

  diag() {
    if (!this._diag) {
      const C = this.covariance();
      const { n } = this;
      this._diag = Float64Array.from({ length: n }, (_, i) => C[i * n + i]);
    }
    return this._diag;
  }

  // Var(f_i − f_j) for every pair i < j in pairIndex order, floored at 1e-12 (best_pair).
  pairVariances() {
    if (!this._pairVariance) {
      const { n } = this;
      const C = this.covariance();
      const d = this.diag();
      const out = new Float64Array(n * (n - 1) / 2);
      let p = 0;
      for (let i = 0; i < n; i++) {
        const ri = i * n;
        for (let j = i + 1; j < n; j++) out[p++] = Math.max((d[i] + d[j]) - 2 * C[ri + j], 1e-12);
      }
      this._pairVariance = out;
    }
    return this._pairVariance;
  }

  // Cholesky factor of the prior K + 1e-8·mean(diag K)·I, row-major lower (prior_root).
  priorRoot() {
    const { scale, length, nugget, linear, split } = this.hyper;
    const key = JSON.stringify([scale, length, nugget, linear, ...(split === undefined ? [] : [split])]);
    return this.roots.get(key, () => {
      const { n } = this;
      const K = new Float64Array(n * n);
      this._kernelLower(K);
      let trace = 0;
      for (let i = 0; i < n; i++) trace += K[i * n + i];
      const jitter = 1e-8 * (trace / n);
      for (let i = 0; i < n; i++) K[i * n + i] += jitter;
      return choleskyLower(K, n);
    });
  }

  // Joint draws over all voices from their normals (Posterior.sample, Matheron's rule): for
  // draw s, z0s[s] (n prior normals) and zs[s] (T normals); f0 = R z0, then
  // f = mean + f0 − KA (root ⊙ B⁻¹ (root ⊙ (f0[first] − f0[second]) + z)).
  // Four draws share each pass over a row of R or KA; every sum runs in index order, so a
  // draw does not depend on the others computed with it.
  drawsFromNormals(z0s, zs) {
    const { n, T, posterior } = this;
    const count = z0s.length;
    const R = this.priorRoot();
    const out = Array.from({ length: count }, () => new Float64Array(n));
    for (let s = 0; s < count; s += 4) {
      const width = Math.min(4, count - s);
      const z0 = z0s[s];
      const z1 = z0s[s + Math.min(1, width - 1)];
      const z2 = z0s[s + Math.min(2, width - 1)];
      const z3 = z0s[s + Math.min(3, width - 1)];
      for (let i = 0; i < n; i++) {
        const ri = i * n;
        let a0 = 0;
        let a1 = 0;
        let a2 = 0;
        let a3 = 0;
        for (let k = 0; k <= i; k++) {
          const r = R[ri + k];
          a0 += r * z0[k];
          a1 += r * z1[k];
          a2 += r * z2[k];
          a3 += r * z3[k];
        }
        out[s][i] = a0;
        if (width > 1) out[s + 1][i] = a1;
        if (width > 2) out[s + 2][i] = a2;
        if (width > 3) out[s + 3][i] = a3;
      }
    }
    if (!T) return out;
    const { first, second, root, L, KA, stride, mean } = posterior;
    const rhs = new Float64Array(T);
    const solved = out.map((f, s) => {
      for (let t = 0; t < T; t++) rhs[t] = root[t] * (f[first[t]] - f[second[t]]) + zs[s][t];
      const x = choSolve(L, T, rhs);
      for (let t = 0; t < T; t++) x[t] *= root[t];
      return x;
    });
    for (let s = 0; s < count; s += 4) {
      const width = Math.min(4, count - s);
      const x0 = solved[s];
      const x1 = solved[s + Math.min(1, width - 1)];
      const x2 = solved[s + Math.min(2, width - 1)];
      const x3 = solved[s + Math.min(3, width - 1)];
      for (let v = 0; v < n; v++) {
        const row = v * stride;
        let a0 = 0;
        let a1 = 0;
        let a2 = 0;
        let a3 = 0;
        for (let t = 0; t < T; t++) {
          const ka = KA[row + t];
          a0 += ka * x0[t];
          a1 += ka * x1[t];
          a2 += ka * x2[t];
          a3 += ka * x3[t];
        }
        out[s][v] = mean[v] + out[s][v] - a0;
        if (width > 1) out[s + 1][v] = mean[v] + out[s + 1][v] - a1;
        if (width > 2) out[s + 2][v] = mean[v] + out[s + 2][v] - a2;
        if (width > 3) out[s + 3][v] = mean[v] + out[s + 3][v] - a3;
      }
    }
    return out;
  }

  drawFromNormals(z0, z) {
    return this.drawsFromNormals([z0], [z])[0];
  }

  // `count` draws from a generator with normal(): per draw, n prior normals then T more (the
  // order of Python's sequential draws). temperature scales each draw's distance from the mean.
  draws(rng, count, temperature = 1) {
    const z0s = [];
    const zs = [];
    for (let s = 0; s < count; s++) {
      z0s.push(Float64Array.from({ length: this.n }, () => rng.normal()));
      zs.push(Float64Array.from({ length: this.T }, () => rng.normal()));
    }
    const out = this.drawsFromNormals(z0s, zs);
    if (temperature !== 1) {
      for (const f of out) for (let i = 0; i < this.n; i++) f[i] = this.mean[i] + temperature * (f[i] - this.mean[i]);
    }
    return out;
  }

  draw(rng, temperature = 1) {
    return this.draws(rng, 1, temperature)[0];
  }
}

// Lower Cholesky factor in place (row-major; only the lower triangle is read or written).
// Four entries of a row are formed together, sharing the loads of that row.
export function choleskyLower(A, n) {
  for (let i = 0; i < n; i++) {
    const ri = i * n;
    let j = 0;
    for (; j + 3 < i; j += 4) {
      const r0 = j * n;
      const r1 = r0 + n;
      const r2 = r1 + n;
      const r3 = r2 + n;
      let s0 = 0;
      let s1 = 0;
      let s2 = 0;
      let s3 = 0;
      for (let k = 0; k < j; k++) {
        const a = A[ri + k];
        s0 += a * A[r0 + k];
        s1 += a * A[r1 + k];
        s2 += a * A[r2 + k];
        s3 += a * A[r3 + k];
      }
      const l0 = (A[ri + j] - s0) / A[r0 + j];
      s1 += l0 * A[r1 + j];
      const l1 = (A[ri + j + 1] - s1) / A[r1 + j + 1];
      s2 += l0 * A[r2 + j];
      s2 += l1 * A[r2 + j + 1];
      const l2 = (A[ri + j + 2] - s2) / A[r2 + j + 2];
      s3 += l0 * A[r3 + j];
      s3 += l1 * A[r3 + j + 1];
      s3 += l2 * A[r3 + j + 2];
      const l3 = (A[ri + j + 3] - s3) / A[r3 + j + 3];
      A[ri + j] = l0;
      A[ri + j + 1] = l1;
      A[ri + j + 2] = l2;
      A[ri + j + 3] = l3;
    }
    for (; j < i; j++) {
      const rj = j * n;
      let s = 0;
      for (let k = 0; k < j; k++) s += A[ri + k] * A[rj + k];
      A[ri + j] = (A[ri + j] - s) / A[rj + j];
    }
    let s = 0;
    for (let k = 0; k < i; k++) s += A[ri + k] * A[ri + k];
    const pivot = A[ri + i] - s;
    if (!(pivot > 0)) throw new LinAlgError(`matrix is not positive definite (pivot ${i})`);
    A[ri + i] = Math.sqrt(pivot);
  }
  return A;
}

// The randomness the rules consume, from a seeded generator (makeRng) or a seed. draws(count)
// gives the same draws as count calls of draw(), computed together.
export function randomSource(view, rng) {
  if (typeof rng === "string" || typeof rng === "number") rng = makeRng(rng);
  return {
    uniform: () => rng.uniform(),
    draw: (temperature = 1) => view.draw(rng, temperature),
    draws: (count, temperature = 1) => view.draws(rng, count, temperature),
  };
}

// ---- pair bookkeeping -----------------------------------------------------------------------------

export function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

// What the Selector records: which unordered pairs were asked, how often each voice was heard,
// and the presented pairs in order. history: [[first, second], ...], oldest first.
export class History {
  constructor(n, history = []) {
    this.n = n;
    this.asked = new Uint8Array(n * (n - 1) / 2);
    this.seen = new Int32Array(n);
    this.pairs = [];
    this.count = 0;
    this.remaining = this.asked.length;
    this.blocked = new Set();
    for (const [i, j] of history) this.record(i, j);
  }

  pairIndex(i, j) {
    const low = Math.min(i, j);
    const high = Math.max(i, j);
    return low * this.n - low * (low + 1) / 2 + (high - low - 1);
  }

  wasAsked(i, j) {
    return Boolean(this.asked[this.pairIndex(i, j)]);
  }

  record(i, j) {
    if (!Number.isInteger(i) || !Number.isInteger(j) || i < 0 || j < 0 || i >= this.n || j >= this.n || i === j) {
      throw new RangeError("a history pair needs two different voice indices");
    }
    const p = this.pairIndex(i, j);
    if (!(this.asked[p] & 1)) this.count += 1;
    if (!this.asked[p]) this.remaining -= 1;
    this.asked[p] |= 1;
    this.seen[i] += 1;
    this.seen[j] += 1;
    this.pairs.push([i, j]);
  }

  // Unplayable pairs affect eligibility without registering an exposure.
  exclude(i, j) {
    const p = this.pairIndex(i, j);
    if (!this.asked[p]) this.remaining -= 1;
    this.asked[p] |= 2;
  }

  block(voice) {
    if (this.blocked.has(voice)) return;
    this.blocked.add(voice);
    for (let j = 0; j < this.n; j++) {
      if (j !== voice) this.exclude(voice, j);
    }
  }

  // Voices that may still be paired with `leader` (partners).
  partners(leader) {
    const allowed = new Uint8Array(this.n);
    for (let j = 0; j < this.n; j++) allowed[j] = j !== leader && !this.wasAsked(leader, j) ? 1 : 0;
    return allowed;
  }

  get exhausted() {
    return this.remaining === 0;
  }
}

function ordered(pair, random) {
  const [a, b] = pair;
  return random.uniform() < 0.5 ? [a, b] : [b, a];
}

// ---- rules ----------------------------------------------------------------------------------------
// Each takes (view, history, ...) and returns an unordered [a, b] (as Python returns it before
// `ordered`) or null.

// Uniform over unasked pairs: two uniforms per try. Python uses numpy's choice(n, 2) instead.
export function randomPair(history, random) {
  if (history.exhausted) return null;
  const eligible = history.blocked.size
    ? Array.from({ length: history.n }, (_, i) => i).filter(i => !history.blocked.has(i)) : null;
  const n = eligible?.length ?? history.n;
  for (;;) {
    const i = Math.min(n - 1, Math.floor(random.uniform() * n));
    let j = Math.min(n - 2, Math.floor(random.uniform() * (n - 1)));
    if (j >= i) j += 1;
    const a = eligible ? eligible[i] : i;
    const b = eligible ? eligible[j] : j;
    if (!history.wasAsked(a, b)) return [a, b];
  }
}

// Least-heard voice first, then the least-heard voice it has not met; ties by n uniforms.
export function coveragePair(history, random) {
  const { n, seen } = history;
  const u = new Float64Array(n);
  for (let i = 0; i < n; i++) u[i] = random.uniform();
  const order = Int32Array.from({ length: n }, (_, i) => i)
    .sort((a, b) => (seen[a] - seen[b]) || (u[a] - u[b]) || (a - b));
  const first = order.find(i => !history.blocked.has(i));
  if (first === undefined) return null;
  for (const second of order) {
    if (first !== second && !history.wasAsked(first, second)) return [first, second];
  }
  return null;
}

// Highest-scoring unasked pair by BALD (best_pair with rule "bald"). As in Python, the pairs
// whose bound reaches the EXACT_POOL-th largest bound are scored first, then every pair whose
// bound beats the best score so far. Returns { pair: [i, j] with i < j, index, score, scored }
// or null when every pair was asked.
export function baldPair(view, history) {
  const { n, mean, lapse } = view;
  const variance = view.pairVariances();
  const shape = lapse ? lapseShape(lapse) : null;
  const count = variance.length;
  const asked = history.asked;
  const bound = new Float64Array(count);
  for (let p = 0; p < count; p++) bound[p] = asked[p] ? -Infinity : baldBound(variance[p], lapse, shape);
  const threshold = count > EXACT_POOL ? kthLargest(bound, EXACT_POOL) : -Infinity;
  let scored = 0;
  // First pass: finite bounds at or above the threshold; the first maximum in pair order.
  let best = -1;
  let bestI = -1;
  let bestJ = -1;
  let top = -Infinity;
  let p = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++, p++) {
      const b = bound[p];
      if (b === -Infinity || b < threshold) continue;
      const score = bald(mean[i] - mean[j], variance[p], lapse, shape);
      scored += 1;
      if (best < 0 || score > top) {
        best = p;
        bestI = i;
        bestJ = j;
        top = score;
      }
    }
  }
  if (best < 0) return null;
  // Second pass: any pair whose bound exceeds that score, replacing it only if strictly better.
  let rest = -1;
  let restI = -1;
  let restJ = -1;
  let restTop = -Infinity;
  p = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++, p++) {
      if (!(bound[p] > top)) continue;
      const score = bald(mean[i] - mean[j], variance[p], lapse, shape);
      scored += 1;
      if (rest < 0 || score > restTop) {
        rest = p;
        restI = i;
        restJ = j;
        restTop = score;
      }
    }
  }
  if (rest >= 0 && restTop > top) return { pair: [restI, restJ], index: rest, score: restTop, scored };
  return { pair: [bestI, bestJ], index: best, score: top, scored };
}

// mean + beta·sd, against the voice with the highest UCB of the difference (ucb_pair).
export function ucbPair(view, history, beta) {
  const { n, mean } = view;
  const d = view.diag();
  const ucb = Float64Array.from(mean, (m, i) => m + beta * Math.sqrt(Math.max(d[i], 0)));
  const order = Int32Array.from({ length: n }, (_, i) => i).sort((a, b) => (ucb[b] - ucb[a]) || (a - b));
  for (const leader of order) {
    const allowed = history.partners(leader);
    if (allowed.some(Boolean)) return [leader, argmax(differenceUcb(view, leader, beta, allowed))];
  }
  return null;
}

// mean_j − mean_leader + beta·sd(f_j − f_leader) over allowed voices, else −∞ (difference_ucb).
export function differenceUcb(view, leader, beta, allowed) {
  const { n, mean } = view;
  const C = view.covariance();
  const d = view.diag();
  const out = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    if (!allowed[j]) {
      out[j] = -Infinity;
      continue;
    }
    const v = Math.max((d[leader] + d[j]) - 2 * C[leader * n + j], 1e-12);
    out[j] = (mean[j] - mean[leader]) + beta * Math.sqrt(Math.max(v, 0));
  }
  return out;
}

// The voices maxvar pairs among: the top share by mean + beta·sd, in index order.
export function maxvarPool(view, topFraction, beta, blocked = new Set()) {
  const { n, mean } = view;
  const order = Int32Array.from({ length: n }, (_, i) => i).filter(i => !blocked.has(i));
  if (topFraction >= 1) return order;
  const d = view.diag();
  const ucb = Float64Array.from(mean, (m, i) => m + beta * Math.sqrt(Math.max(d[i], 0)));
  order.sort((a, b) => (ucb[b] - ucb[a]) || (a - b));
  return order.slice(0, Math.max(2, Math.ceil(topFraction * order.length))).sort();
}

// Most uncertain unasked difference within maxvarPool (maxvar_pair). Returns
// { pair, variance, fallback } where fallback is "ucb" when the pool is exhausted.
export function maxvarPair(view, history, { top_fraction: topFraction, beta }) {
  const { n } = view;
  const C = view.covariance();
  const d = view.diag();
  const pool = maxvarPool(view, topFraction, beta, history.blocked);
  let best = -Infinity;
  let pair = null;
  for (let x = 0; x < pool.length; x++) {
    const a = pool[x];
    for (let y = x + 1; y < pool.length; y++) {
      const b = pool[y];
      if (history.wasAsked(a, b)) continue;
      const v = (d[a] + d[b]) - 2 * C[a * n + b];
      if (v > best) {
        best = v;
        pair = [a, b];
      }
    }
  }
  if (pair) return { pair, variance: best, fallback: null };
  return { pair: topFraction < 1 ? ucbPair(view, history, beta) : null, variance: -Infinity, fallback: "ucb" };
}

// Greedy areas of draw winners (Selector.areas): voices by wins, then mean, join the nearest
// area whose first voice is within reach, else start one. Areas come back by win mass.
export function areas(winners, mean, geometry, reach) {
  const { n, distance } = geometry;
  const wins = new Int32Array(n);
  for (const w of winners) wins[w] += 1;
  const won = [];
  for (let i = 0; i < n; i++) if (wins[i]) won.push(i);
  won.sort((a, b) => (wins[b] - wins[a]) || (mean[a] > mean[b] ? -1 : mean[a] < mean[b] ? 1 : a - b));
  const reps = [];
  const members = [];
  const mass = [];
  const area = new Int32Array(n).fill(-1);
  for (const voice of won) {
    if (reps.length) {
      let nearest = 0;
      for (let k = 1; k < reps.length; k++) {
        if (distance[voice * n + reps[k]] < distance[voice * n + reps[nearest]]) nearest = k;
      }
      if (distance[voice * n + reps[nearest]] <= reach) {
        members[nearest].push(voice);
        mass[nearest] += wins[voice];
        area[voice] = nearest;
        continue;
      }
    }
    area[voice] = reps.length;
    reps.push(voice);
    members.push([voice]);
    mass.push(wins[voice]);
  }
  const order = mass.map((_, k) => k).sort((a, b) => (mass[b] - mass[a]) || (a - b));
  const rank = new Int32Array(order.length);
  order.forEach((k, r) => { rank[k] = r; });
  for (const voice of won) area[voice] = rank[area[voice]];
  return { reps: order.map(k => reps[k]), members: order.map(k => members[k]), mass: order.map(k => mass[k]), area };
}

// Compare the liked areas the draws believe in, two at a time (modes_pair), given the argmax
// voice of each draw. Returns { pair, via } with via "areas", "outside" or "ucb".
export function modesFromWinners(view, history, geometry, winners, { radius, recent, beta }) {
  const { n, distance } = geometry;
  const reach = radius * geometry.median;
  const { reps, members, mass } = areas(winners, view.mean, geometry, reach);
  const latest = recent ? history.pairs.slice(-recent) : [];
  const couples = [];
  for (let a = 0; a < reps.length; a++) for (let b = a + 1; b < reps.length; b++) couples.push([a, b]);
  couples.sort((p, q) => (mass[q[0]] * mass[q[1]] - mass[p[0]] * mass[p[1]]));   // stable
  for (const [a, b] of couples) {
    const ra = reps[a] * n;
    const rb = reps[b] * n;
    const near = (row, voice) => distance[row + voice] <= reach;
    if (latest.some(([x, y]) => (near(ra, x) && near(rb, y)) || (near(ra, y) && near(rb, x)))) continue;
    for (const x of members[a]) {
      for (const y of members[b]) if (!history.wasAsked(x, y)) return { pair: [x, y], via: "areas" };
    }
  }
  return outsidePair(view, history, geometry, reps, reach, beta);
}

// The leading area's winner against the best UCB voice outside every known area.
export function outsidePair(view, history, geometry, reps, reach, beta) {
  const { n, distance } = geometry;
  const leader = reps[0];
  const allowed = history.partners(leader);
  let any = false;
  for (let j = 0; j < n; j++) {
    if (!allowed[j]) continue;
    let nearest = Infinity;
    for (const rep of reps) nearest = Math.min(nearest, distance[rep * n + j]);
    allowed[j] = nearest > reach ? 1 : 0;
    any ||= allowed[j] === 1;
  }
  if (any) return { pair: [leader, argmax(differenceUcb(view, leader, beta, allowed))], via: "outside" };
  return { pair: ucbPair(view, history, beta), via: "ucb" };
}

function eligibleWinner(values, blocked) {
  if (!blocked.size) return argmax(values);
  let winner = -1;
  for (let i = 0; i < values.length; i++) {
    if (!blocked.has(i) && (winner < 0 || values[i] > values[winner])) winner = i;
  }
  return winner;
}

export function modesPair(view, history, geometry, random, knobs) {
  const draws = random.draws ? random.draws(knobs.draws, 1) : Array.from({ length: knobs.draws }, () => random.draw(1));
  const winners = Int32Array.from(draws, draw => eligibleWinner(draw, history.blocked));
  return { ...modesFromWinners(view, history, geometry, winners, knobs), winners };
}

// Thompson argmax distinct from the leader and `exclude`, resampled up to RETRIES times; then
// the best allowed voice of the last draw (challenger).
export function challenger(history, random, leader, temperature, exclude = [], unasked = true) {
  const { n } = history;
  const allowed = unasked ? history.partners(leader) : Uint8Array.from({ length: n }, (_, j) => (j !== leader && !history.blocked.has(j) ? 1 : 0));
  for (const voice of exclude) allowed[voice] = 0;
  if (!allowed.some(Boolean)) return null;
  let f = null;
  for (let r = 0; r < RETRIES; r++) {
    f = random.draw(temperature);
    const best = eligibleWinner(f, history.blocked);
    if (allowed[best]) return best;
  }
  let best = -1;
  for (let j = 0; j < n; j++) if (allowed[j] && (best < 0 || f[j] > f[best])) best = j;
  return best;
}

// Top-two Thompson for duels (top_two_pair).
export function topTwoPair(history, random, { beta, temperature }) {
  let leader = eligibleWinner(random.draw(temperature), history.blocked);
  let excluded = [];
  if (random.uniform() >= beta) {
    const replacement = challenger(history, random, leader, temperature, [], false);
    if (replacement !== null) {
      excluded = [leader];
      leader = replacement;
    }
  }
  let second = challenger(history, random, leader, temperature, excluded);
  if (second === null && excluded.length) second = challenger(history, random, leader, temperature);
  return second === null ? null : [leader, second];
}

// ---- the selector ---------------------------------------------------------------------------------

export function epsilonAt(strategy, trial) {
  return strategy.decay === 1 ? strategy.epsilon : strategy.epsilon * strategy.decay ** trial;
}

// The next pair (Selector.next_pair). strategy: from parseStrategy; view: a PosteriorView;
// history: a History or a list of presented pairs; random: { uniform, draw }; geometry: a
// PoolGeometry (needed by modes); trial: zero-based comparison index (default: the history
// length). Returns { pair: [first, second] in presentation order, rule, via } where rule is
// the sub-rule the schedule chose and via says what produced the pair when that differs (a
// fallback), or null when every pair has been asked.
export function choosePair({ strategy, view, history, random, geometry = null, trial = undefined }) {
  if (!(history instanceof History)) history = new History(view.n, history);
  if (trial === undefined) trial = history.pairs.length;
  if (history.exhausted) return null;
  let rule = strategy.rule;
  if (!EXPLORE.includes(rule) && random.uniform() < epsilonAt(strategy, trial)) rule = strategy.explore;
  if (rule === "mix") {
    if (trial < strategy.warmup) {
      rule = "bald";
    } else {
      const u = random.uniform();
      let k = 0;
      while (k < strategy.mixCdf.length - 1 && strategy.mixCdf[k] <= u) k += 1;
      rule = strategy.mixRules[k];
    }
  }
  const fallback = () => ({ pair: randomPair(history, random), rule, via: "random" });
  if (rule === "random") return { pair: randomPair(history, random), rule, via: rule };
  if (rule === "coverage") {
    const pair = coveragePair(history, random);
    return pair ? { pair: ordered(pair, random), rule, via: rule } : fallback();
  }
  if (rule === "bald") {
    const best = baldPair(view, history);
    return best ? { pair: ordered(best.pair, random), rule, via: rule } : fallback();
  }
  let pair = null;
  let via = rule;
  if (rule === "maxvar") {
    const result = maxvarPair(view, history, strategy.knobs.maxvar);
    pair = result.pair;
    via = result.fallback ?? rule;
  } else if (rule === "ucb") {
    pair = ucbPair(view, history, strategy.knobs.ucb.beta);
  } else if (rule === "modes") {
    if (!geometry) throw new Error("modes needs the pool geometry");
    const result = modesPair(view, history, geometry, random, strategy.knobs.modes);
    pair = result.pair;
    via = result.via === "areas" ? rule : `${rule}:${result.via}`;
  } else if (rule === "top-two-thompson") {
    pair = topTwoPair(history, random, strategy.knobs["top-two-thompson"]);
  } else {
    throw new Error(`rule ${rule} is not ported`);
  }
  return pair ? { pair: ordered(pair, random), rule, via } : fallback();
}

// Convenience: the next pair from a GpModel and a seed (or makeRng generator).
export function nextPair(model, strategy, rng, history, { geometry = null, roots = undefined, view = null } = {}) {
  view ??= new PosteriorView(model, roots);
  const parsed = strategy?.knobs ? strategy : parseStrategy(strategy);
  return choosePair({ strategy: parsed, view, history, random: randomSource(view, rng), geometry });
}
