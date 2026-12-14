// Run with: node --test tests/
// Parity of web/gp.mjs with bench/model.py (fixtures from bench/export_parity.py), plus checks of
// the port that need no fixtures.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";
import {
  FALLBACK_PENALTY, GpModel, GpSpace, epBasis, erf, erfc, evidenceAtMode, fitEp, fitMode, laplace,
  likelihoodTerms, logNdtr, makeRng, ndtr, observedHalfLogdet, refitScore, retryMode, LinAlgError,
} from "../web/gp.mjs";
import { poolFromVoices, votesToComparisons } from "../web/voices-model.mjs";
import { TOLERANCE, compareCase, maxAbsolute, maxRelative, spaceFromRows } from "./gp-parity.mjs";

const fixture = name => {
  const url = new URL(`fixtures/${name}`, import.meta.url);
  assert.ok(existsSync(url), `missing tests/fixtures/${name}: run OPENBLAS_NUM_THREADS=1 .venv/bin/python -m bench.export_parity`);
  return JSON.parse(readFileSync(url, "utf8"));
};

// ---- parity with Python -----------------------------------------------------------------------

test("normal CDF and log CDF match scipy", () => {
  const { special } = fixture("gp-parity-small.json");
  assert.ok(maxRelative(special.x.map(ndtr), special.ndtr) < 1e-12);
  assert.ok(maxRelative(special.x.map(logNdtr), special.log_ndtr) < 1e-12);
});

test("likelihood terms match for every lapse, including zero", () => {
  for (const c of fixture("gp-parity-small.json").likelihood) {
    const terms = likelihoodTerms(Float64Array.from(c.g), Float64Array.from(c.y), c.lapse);
    assert.ok(maxRelative([terms.logP], [c.log_p]) < 1e-12, `lapse ${c.lapse} log p`);
    assert.ok(maxRelative(terms.gradient, c.gradient) < 1e-12, `lapse ${c.lapse} gradient`);
    assert.ok(maxRelative(terms.fisher, c.fisher) < 1e-12, `lapse ${c.lapse} fisher`);
  }
});

test("signed observed-curvature factor matches, including the non-PD fallback", () => {
  for (const c of fixture("gp-parity-small.json").factor) {
    const T = c.curvature.length;
    const Kg = Float64Array.from(c.Kg.flat());
    if (c.half_logdet === null) {
      assert.throws(() => observedHalfLogdet(Kg, T, Float64Array.from(c.curvature)), LinAlgError);
    } else {
      assert.ok(maxRelative([observedHalfLogdet(Kg, T, Float64Array.from(c.curvature))], [c.half_logdet]) < 1e-10);
    }
  }
});

test("Laplace mode and evidence match on small hand-made cases", () => {
  for (const c of fixture("gp-parity-small.json").laplace) {
    const fit = laplace(Float64Array.from(c.Kg.flat()), Float64Array.from(c.y), null, c.lapse,
      { fast: true, evidence: c.evidence_kind });
    const label = `lapse ${c.lapse} ${c.evidence_kind}`;
    assert.ok(maxRelative(fit.a, c.a) < TOLERANCE, `${label}: a`);
    assert.ok(maxRelative(fit.gradient, c.gradient) < TOLERANCE, `${label}: gradient`);
    assert.ok(maxRelative([fit.evidence], [c.evidence]) < TOLERANCE, `${label}: evidence`);
  }
});

test("EP matches Python on singular support, including skipped sites and the sweep cap", () => {
  for (const c of fixture("gp-parity-small.json").ep) {
    const basis = epBasis(Float64Array.from(c.Kg.flat()), c.y.length);
    assert.equal(basis.rank, c.rank);
    const result = fitEp(basis, c.y, c.lapse, { maxSweeps: c.max_sweeps });
    assert.equal(result.converged, c.converged);
    assert.ok(maxRelative([result.evidence], [c.evidence]) < TOLERANCE);
    if (result.converged) assert.ok(result.skipped > 0);
  }
  const basis = epBasis(Float64Array.from([2, -1, 1, -1, 2, 1, 1, 1, 2]), 3);
  assert.equal(basis.rank, 2); // (0 − 1) + (1 − 2) = 0 − 2
  assert.throws(() => epBasis(Float64Array.of(0, 1, 1, 0), 2), LinAlgError);
});

for (const name of ["gp-parity-small.json", "gp-parity-shaped.json"]) {
  test(`model replays match Python (${name})`, () => {
    const data = fixture(name);
    const space = spaceFromRows(data.pcs);
    for (const testCase of data.cases) {
      const result = compareCase(space, testCase);
      assert.deepEqual(result.mismatches, [], testCase.name);
      for (const [quantity, error] of Object.entries(result.errors)) {
        assert.ok(error < TOLERANCE, `${testCase.name}: ${quantity} relative error ${error}`);
      }
    }
  });
}

test("pc10+raw pool, refits and lagged posterior match Python", () => {
  const data = fixture("gp-parity-raw.json");
  const pool = poolFromVoices(data.explorer);
  assert.deepEqual(pool.ids, data.raw.map((_, i) => String(i)));
  assert.deepEqual(pool.rawNames, data.raw_names);
  assert.ok(maxAbsolute(pool.raw, data.raw.flat()) < 1e-12);
  const space = new GpSpace(pool.pcs, pool.n, pool.d, pool);
  for (const testCase of data.cases) {
    const result = compareCase(space, testCase);
    assert.deepEqual(result.mismatches, [], testCase.name);
    assert.ok(result.meanAbsolute < 1e-9, `${testCase.name}: mean absolute error ${result.meanAbsolute}`);
    for (const [quantity, error] of Object.entries(result.errors)) {
      assert.ok(error < TOLERANCE, `${testCase.name}: ${quantity} relative error ${error}`);
    }
  }
});

test("the negative-curvature fixture exercises the signed factorization", () => {
  const testCase = fixture("gp-parity-small.json").cases.find(c => c.name.startsWith("negative-curvature"));
  assert.ok(testCase.negative_curvature_fits > 0);
  assert.ok(testCase.checkpoints.some(point => point.candidates.some(c => c.negative > 0 && !c.fell_back)));
});

// ---- checks that need no fixtures -------------------------------------------------------------

// erf by its Taylor series and erfc by its continued fraction, both accurate in double precision.
function erfSeries(x) {
  let sum = 0;
  let term = x;
  for (let n = 0; n < 200; n++) {
    sum += term / (2 * n + 1);
    term *= -x * x / (n + 1);
    if (Math.abs(term) < 1e-22 * Math.abs(sum)) break;
  }
  return 2 / Math.sqrt(Math.PI) * sum;
}

function erfcFraction(x) {
  let f = 0;
  for (let k = 300; k >= 1; k--) f = (k / 2) / (x + f);
  return Math.exp(-x * x) / Math.sqrt(Math.PI) / (x + f);
}

test("error functions are accurate to double precision", () => {
  for (let x = -2; x <= 2; x += 0.0137) {  // the series loses accuracy to cancellation beyond 2
    assert.ok(Math.abs(erf(x) - erfSeries(x)) <= 2e-14 * Math.max(Math.abs(erfSeries(x)), 1e-3), `erf(${x})`);
  }
  for (let x = 2.2; x <= 26; x += 0.0173) {
    assert.ok(Math.abs(erfc(x) - erfcFraction(x)) <= 1e-13 * erfcFraction(x), `erfc(${x})`);
  }
  for (let x = -37; x <= -1.5; x += 0.0191) {
    const reference = Math.log(erfcFraction(-x / Math.SQRT2) / 2);
    assert.ok(Math.abs(logNdtr(x) - reference) <= 1e-13 * Math.abs(reference), `logNdtr(${x})`);
  }
  assert.equal(ndtr(0), 0.5);
  assert.ok(Number.isFinite(logNdtr(-1e4)) && logNdtr(-1e4) < -4e7);
});

function syntheticModel(options, count = 47, seed = 3) {
  const rng = makeRng(seed);
  const n = 30;
  const rows = Array.from({ length: n }, () => Array.from({ length: 4 }, () => rng.normal()));
  const space = new GpSpace(rows);
  const model = new GpModel(space, options);
  const comparisons = [];
  for (let t = 0; t < count; t++) {
    const i = Math.floor(rng.uniform() * n);
    const j = (i + 1 + Math.floor(rng.uniform() * (n - 1))) % n;
    comparisons.push([i, j, rows[i][0] - rows[j][0] + 0.5 * rng.normal() > 0]);
    model.add(...comparisons.at(-1));
  }
  return { space, model, comparisons };
}

test("the posterior is stationary and its variances agree with its covariance", () => {
  for (const options of [{ lapse: 0.04, evidence: "fisher" }, { lapse: "fit" }, { lapse: 0 }]) {
    const { space, model } = syntheticModel(options);
    const post = model.posterior;
    const T = model.T;
    const K = (i, j) => space.kernelEntry(i, j, model.w);
    // g = Kg a and g = Kg ∇log p at the mode.
    let worst = 0;
    for (let t = 0; t < T; t++) {
      let g = 0;
      let h = 0;
      for (let u = 0; u < T; u++) {
        const [f, s, f2, s2] = [model.first[t], model.second[t], model.first[u], model.second[u]];
        const k = K(f, f2) - K(f, s2) - K(s, f2) + K(s, s2);
        g += k * post.a[u];
        h += k * post.gradient[u];
      }
      worst = Math.max(worst, Math.abs(g - h));
    }
    assert.ok(worst < 1e-7, `stationarity ${worst}`);
    const C = post.covariance([0, 1, 2]);
    const variance = post.pairVariance([0, 0, 1], [1, 2, 2]);
    assert.ok(Math.abs(variance[0] - (C[0] + C[4] - 2 * C[1])) < 1e-10);
    assert.ok(Math.abs(variance[2] - (C[4] + C[8] - 2 * C[5])) < 1e-10);
    for (let i = 0; i < 3; i++) assert.ok(C[i * 4] > 0 && C[i * 4] <= K(i, i) + 1e-12);
    const probability = post.choiceProbability([0, 1], [1, 0]);
    assert.ok(Math.abs(probability[0] + probability[1] - 1) < 1e-12);
  }
});

test("a dense posterior covariance agrees with the factored one", () => {
  const { space, model } = syntheticModel({ lapse: 0.08, evidence: "fisher" }, 23);
  const post = model.posterior;
  const T = model.T;
  const n = space.n;
  // Σ = K − K Aᵀ (W⁻¹ + A K Aᵀ)⁻¹ A K with W the Fisher information at the mode, checked on two voices.
  const fisher = post.root.map(root => root * root);
  const K = (i, j) => space.kernelEntry(i, j, model.w);
  const KA = (v, t) => K(v, model.first[t]) - K(v, model.second[t]);
  const M = Array.from({ length: T }, (_, t) => Array.from({ length: T }, (_, u) =>
    KA(model.first[t], u) - KA(model.second[t], u) + (t === u ? 1 / fisher[t] : 0)));
  const solve = b => {  // Gaussian elimination on a copy
    const A = M.map(row => [...row]);
    const x = [...b];
    for (let c = 0; c < T; c++) {
      for (let r = c + 1; r < T; r++) {
        const factor = A[r][c] / A[c][c];
        for (let k = c; k < T; k++) A[r][k] -= factor * A[c][k];
        x[r] -= factor * x[c];
      }
    }
    for (let r = T - 1; r >= 0; r--) {
      let s = x[r];
      for (let k = r + 1; k < T; k++) s -= A[r][k] * x[k];
      x[r] = s / A[r][r];
    }
    return x;
  };
  for (const [i, j] of [[0, 0], [3, 7], [n - 1, 5]]) {
    const right = solve(Array.from({ length: T }, (_, t) => KA(j, t)));
    let reduce = 0;
    for (let t = 0; t < T; t++) reduce += KA(i, t) * right[t];
    assert.ok(Math.abs(post.covariance([i, j])[1] - (K(i, j) - reduce)) < 1e-9, `cov(${i}, ${j})`);
  }
});

test("restore reproduces a one-by-one replay", () => {
  for (const options of [{ lapse: 0.04, evidence: "fisher" }, { lapse: "fit" }, { evidence: "ep" }]) {
    for (const count of [7, 30, 47]) {
      const { space, model, comparisons } = syntheticModel(options, count);
      const restored = new GpModel(space, options).restore(comparisons);
      assert.deepEqual(restored.hyper, model.hyper);
      assert.deepEqual(restored.posterior.mean, model.posterior.mean, `${count} comparisons`);
      assert.equal(restored.evidenceFallbacks, model.evidenceFallbacks);
    }
  }
});

test("a lagged restore skips superseded refits but matches the replay", () => {
  for (const refitLag of [3, 8, 18]) {
    const options = { evidence: "ep", refitLag };
    for (const count of [12, 27, 38, 47, 58, 66]) {
      const { space, model, comparisons } = syntheticModel(options, count);
      const restored = new GpModel(space, options).restore(comparisons);
      const label = `lag ${refitLag}, ${count} comparisons`;
      assert.deepEqual(restored.hyper, model.hyper, label);
      assert.deepEqual(restored.posterior.mean, model.posterior.mean, label);
      assert.deepEqual(restored._pendingRefits.map(p => p.at), model._pendingRefits.map(p => p.at), label);
      assert.deepEqual(restored.refitApplications, model.refitApplications.slice(-restored.refitApplications.length || model.refitApplications.length), label);
    }
  }
});

test("restore follows the replay warm starts on the five-voice review example", () => {
  const space = new GpSpace([[2.6, 0.5], [-0.7, -0.1], [-0.1, -0.8], [0.3, -1.4], [-0.4, 1]]);
  const options = { lapse: 0.04, evidence: "fisher" };
  const comparisons = "04 13 24 01 14 24 01 13 14 04 34 24 14 04 01 01 03 02 04 14 20 42"
    .split(" ").map(([a, b]) => [+a, +b, true]);
  const replayed = new GpModel(space, options);
  for (const comparison of comparisons) replayed.add(...comparison);
  const restored = new GpModel(space, options).restore(comparisons);
  assert.deepEqual(restored.hyper, replayed.hyper);
  assert.deepEqual(restored.posterior.mean, replayed.posterior.mean);
  assert.ok(restored.posterior.mean[2] > 1.8);
});

test("invalid adds and restores leave history and posterior untouched", () => {
  const space = new GpSpace([[0], [1], [2]]);
  const model = new GpModel(space);
  const prior = model.posterior;
  for (const comparison of [[999, 0, true], [-1, 0, true], ["1", 0, true], [0.5, 0, true],
    [0, 0, true], [0, 1, "false"], [0, 1]]) {
    assert.throws(() => model.add(...comparison));
    assert.throws(() => model.restore([[0, 1, true], comparison]));
  }
  assert.throws(() => model.restore([[0, 1, true], , [0, 1, true]]));
  assert.equal(model.T, 0);
  assert.deepEqual(model.first, []);
  assert.deepEqual(model.second, []);
  assert.equal(model.posterior, prior);
  model.restore([[0, 1, true]]);
  assert.equal(model.T, 1);
});

test("extreme zero-lapse gradients use the inverse Mills ratio in either tail", () => {
  const terms = likelihoodTerms([-1e8, 1e8, -1e200], [1, -1, 1], 0);
  assert.ok(maxRelative(terms.gradient, [1e8, -1e8, 1e200]) < 1e-14);
  assert.deepEqual([...terms.fisher], [0, 0, 0]);
});

test("a capped mode reports its residual and converges when retried", () => {
  const Kg = Float64Array.of(4, 1, 1, 4);
  const y = Float64Array.of(1, -1);
  const initial = fitMode(Kg, y, null, 0.04, true, 1);
  assert.equal(initial.converged, false);
  assert.ok(initial.residual > 1e-8);
  const retried = retryMode(Kg, y, initial, 0.04);
  assert.equal(retried.converged, true);
  assert.ok(retried.residual < 1e-8);
});

test("refit retries a competitive capped candidate before choosing it", () => {
  const space = new GpSpace([[0.3, -0.3], [0.3, -0.2], [0.6, 0.8], [-0.5, -0.2], [-1.1, -0.2]]);
  const history = "14+ 02- 32- 43- 40- 13+ 34+ 23+ 40- 34+ 12- 01+ 04- 21+ 02- 41- 42- 01+ 42- 21- 43- 41- 24+ 10- 23+"
    .split(" ").map(([a, b, chosen]) => [+a, +b, chosen === "+"]);
  const model = new GpModel(space, { lapse: 0.15, evidence: "hessian", retryUnconverged: true }).restore(history);
  model.refit();
  const winner = model.lastRefit.candidates.find(c => c.hyper === model.lastRefit.chosen);
  assert.equal(winner.hyper.length, 1.4);
  assert.equal(winner.hyper.scale, 4);
  assert.equal(winner.retried, true);
  assert.equal(winner.converged, true);
  assert.ok(winner.residual < 1e-8);
});

test("posterior draws are seeded and have the posterior moments", () => {
  const { model } = syntheticModel({ lapse: 0.04, evidence: "fisher" });
  const post = model.posterior;
  const index = [0, 5, 9];
  const first = post.draws(index, 3, makeRng("seed"));
  assert.deepEqual(post.draws(index, 3, makeRng("seed")), first);
  const draws = post.draws(index, 40000, makeRng(7));
  const C = post.covariance(index);
  for (let a = 0; a < 3; a++) {
    const mean = draws.reduce((s, f) => s + f[a], 0) / draws.length;
    assert.ok(Math.abs(mean - post.mean[index[a]]) < 4 * Math.sqrt(C[a * 4] / draws.length) + 1e-9);
    for (let b = 0; b < 3; b++) {
      const cov = draws.reduce((s, f) => s + (f[a] - post.mean[index[a]]) * (f[b] - post.mean[index[b]]), 0) / draws.length;
      assert.ok(Math.abs(cov - C[a * 3 + b]) < 0.05 * Math.sqrt(C[a * 4] * C[b * 4]), `cov ${a} ${b}`);
    }
  }
});

test("duplicate draw indices share one sample from the unique-voice posterior", () => {
  const { model } = syntheticModel({ lapse: 0.04, evidence: "fisher" }, 12);
  const distinct = model.posterior.draws([5, 0, 9], 3, makeRng(3));
  const repeated = model.posterior.draws([5, 0, 5, 9, 0], 3, makeRng(3));
  assert.deepEqual(repeated, distinct.map(([a, b, c]) => Float64Array.of(a, b, a, c, b)));
});

test("Fisher fallback ranks a non-PD Hessian candidate last", () => {
  // Two lapsed points with strong pull: positive determinant, two negative eigenvalues.
  const Kg = Float64Array.from([100, 0, 0, 100]);
  const g = Float64Array.from([-3, -3]);
  const terms = likelihoodTerms(g, Float64Array.from([1, 1]), 0.15);
  const fit = { a: g.map(v => v / 100), g, ...terms };
  const hessian = evidenceAtMode(Kg, fit, "hessian");
  assert.equal(hessian.fellBack, true);
  assert.equal(hessian.evidence, evidenceAtMode(Kg, fit, "fisher").evidence);
  assert.deepEqual(refitScore(Kg, fit, "ep", { converged: false }), {
    evidence: hessian.evidence - FALLBACK_PENALTY, fellBack: true, method: "fisher",
  });
  const valid = fitMode(Kg, Float64Array.of(1, 1), null, 0.04);
  assert.deepEqual(refitScore(Kg, valid, "ep"), {
    evidence: evidenceAtMode(Kg, valid, "hessian").evidence, fellBack: true, method: "hessian",
  });
});

test("unported options are refused", () => {
  const space = new GpSpace([[0, 1], [1, 0], [2, 2]]);
  for (const options of [{ average: "bma" }, { ard: true }, { learnMix: true }, { additive: true },
    { inputs: "raw" }, { lapse: "best" }, { lapse: -0.1 }, { lapse: 1e-320 }, { evidence: "ep", lapse: "fit" }]) {
    assert.throws(() => new GpModel(space, options), Error, JSON.stringify(options));
  }
});

// ---- voices.json and votes --------------------------------------------------------------------

test("the pool reads PCA columns, prefers Grandfather and skips incomplete voices", () => {
  const data = {
    axes: [{ group: "PCA" }, { group: "Measurements" }, { group: "PCA" }],
    voices: [
      { id: "spk1", values: { grandfather: [1, 9, 2], rainbow: [5, 5, 5] } },
      { id: "spk2", values: { grandfather: null, rainbow: [3, 9, 4] } },
      { id: "spk3", values: { grandfather: [1, null, 2], rainbow: [5, 5, 5] } },
      { id: "spk4", values: { grandfather: [], rainbow: [6, 0, 7] } },
      { id: "spk5", values: {} },
    ],
  };
  const pool = poolFromVoices(data);
  assert.deepEqual(pool.ids, ["spk1", "spk2", "spk4"]);
  assert.deepEqual([...pool.pcs], [1, 2, 3, 4, 6, 7]);
  assert.equal(pool.d, 2);
});

test("votes become comparisons; Both, Neither and Skip carry none", () => {
  const pool = { index: new Map([["spk1", 0], ["spk2", 1], ["spk3", 2]]) };
  const vote = (a, b, answer) => ({ answer, a: { clip: "c1", voice: `clac:${a}` }, b: { clip: "c2", voice: `clac:${b}` } });
  const { comparisons, skipped } = votesToComparisons([
    vote("spk1", "spk2", "a"), vote("spk3", "spk1", "b"), vote("spk1", "spk2", "both"),
    vote("spk1", "spk2", "neither"), vote("spk1", "spk2", "skip"), vote("spk1", "spk9", "a"),
    vote("spk2", "spk2", "a"),
  ], pool);
  assert.deepEqual(comparisons, [[0, 1, true], [2, 0, false]]);
  assert.deepEqual(skipped, { noChoice: 3, unknownVoice: 1, sameVoice: 1 });
});
