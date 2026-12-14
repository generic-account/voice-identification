// Shared by tests/acquire.test.mjs and scripts/check_rules_parity.mjs: replay a Python reference
// (bench/export_rules_parity.py) through web/acquire.mjs and web/shortlist.mjs.
//
// Each state is scored twice:
// - "factors": the browser view is built from Python's own posterior factors (mean, root, L),
//   so scores test the rule code alone and must match to about 1e-9;
// - "model": a GpModel restored from the same comparisons, as the site will run it; its choices
//   must match too (its posterior agrees with Python's to the GP port's tolerance).
// Randomness is replayed from the recorded uniforms and draws; a call that ended in numpy's
// random_pair cannot be replayed, so only its rule and validity are checked.
import { GpModel, GpSpace, Posterior, makeRng } from "../web/gp.mjs";
import {
  History, PosteriorView, RootCache, areas, bald, baldBound, baldPair, choosePair, coveragePair,
  differenceUcb, maxvarPair, maxvarPool, modesFromWinners, parseStrategy, topTwoPair, ucbPair,
} from "../web/acquire.mjs";
import { PoolGeometry } from "../web/geometry.mjs";
import { shortlists } from "../web/shortlist.mjs";
import { maxRelative } from "./gp-parity.mjs";

export const SCORE_TOLERANCE = 1e-9;

export function decode(text) {
  const bytes = Buffer.from(text, "base64");
  return new Float64Array(new Uint8Array(bytes).buffer);
}

// Largest relative difference that treats equal infinities as equal.
function maxRelativeFinite(js, py) {
  const a = [];
  const b = [];
  for (let i = 0; i < py.length; i++) {
    if (!Number.isFinite(py[i]) || !Number.isFinite(js[i])) {
      if (js[i] !== py[i]) return Infinity;
      continue;
    }
    a.push(js[i]);
    b.push(py[i]);
  }
  return b.length ? maxRelative(a, b) : 0;
}

// Row-major T × T lower triangle from its packed rows (numpy tril_indices order).
function unpackLower(packed, T) {
  const L = new Float64Array(T * T);
  let at = 0;
  for (let i = 0; i < T; i++) for (let j = 0; j <= i; j++) L[i * T + j] = packed[at++];
  return L;
}

// A Posterior with Python's factors: KA from the kernel, then V lazily, as GpModel builds it.
export function posteriorFromFactors(space, state) {
  const w = GpSpace.weights(state.hyper);
  const T = state.comparisons.length;
  const n = space.n;
  const first = Int32Array.from(state.comparisons, c => c[0]);
  const second = Int32Array.from(state.comparisons, c => c[1]);
  const KA = new Float64Array(n * T);
  for (let t = 0; t < T; t++) {
    const kf = space.kernelColumn(first[t], w);
    const ks = space.kernelColumn(second[t], w);
    for (let v = 0; v < n; v++) KA[v * T + t] = kf[v] - ks[v];
  }
  const posterior = Object.assign(Object.create(Posterior.prototype), {
    space, w, KA, stride: T, first, second, lapse: state.lapse, _V: null, T,
    mean: decode(state.mean), a: decode(state.a), root: decode(state.root), L: unpackLower(decode(state.L), T),
  });
  return { posterior, space, w, hyper: state.hyper };
}

// Recorded randomness: uniforms in order, then draws (full, top-16, or one-hot winners). After
// the log runs out (numpy's random_pair), uniforms come from a seeded generator.
export function replay(call, n) {
  const extra = makeRng("replay");
  const used = { uniforms: 0, draws: 0, extra: 0 };
  const draws = call.winners
    ? call.winners.map(w => ({ winner: w }))
    : call.draws ?? [];
  return {
    used,
    uniform() {
      if (used.uniforms < call.uniforms.length) return call.uniforms[used.uniforms++];
      used.extra += 1;
      return extra.uniform();
    },
    draw() {
      const entry = draws[used.draws++];
      if (!entry) throw new Error("the replay ran out of recorded draws");
      if (entry.full) return decode(entry.full);
      const f = new Float64Array(n).fill(-Infinity);
      if (entry.winner !== undefined) f[entry.winner] = 1;
      else entry.top.forEach((voice, k) => { f[voice] = entry.values[k]; });
      return f;
    },
  };
}

const same = (a, b) => a !== null && b !== null && a.length === b.length && a.every((v, i) => v === b[i]);

// What Python's trace says produced the pair, in choosePair's `via` terms.
export function expectedVia(trace) {
  const last = trace[trace.length - 1];
  if (trace.length > 1 && last === "random") return "random";
  if (trace[0] === "modes" && trace.length > 1) return `modes:${last}`;
  return last;
}

export class Checker {
  constructor(reference) {
    this.pcs = reference.pcs;
    this.space = new GpSpace(reference.pcs.map(row => Float64Array.from(row)));
    this.geometry = new PoolGeometry(reference.pcs);
    this.strategies = Object.fromEntries(Object.entries(reference.strategies)
      .map(([name, config]) => [name, parseStrategy(config)]));
    this.roots = new RootCache(4);
    this.errors = {
      covariance: 0, diag: 0, sample: 0, baldVariance: 0, baldBound: 0, baldScore: 0,
      maxvarVariance: 0, differenceUcb: 0, modelMean: 0, selectorMedian: 0, kernelMedian: 0,
    };
    this.counts = { states: 0, choices: 0, matched: 0, randomPairs: 0, shortlists: 0 };
    this.mismatches = [];
  }

  track(name, value) {
    this.errors[name] = Math.max(this.errors[name], value);
  }

  expect(where, ok, message) {
    this.counts.choices += 1;
    if (ok) this.counts.matched += 1;
    else this.mismatches.push(`${where}: ${message}`);
  }

  // Replay one state through the factor view, then the model view.
  check(state) {
    const { space, geometry } = this;
    this.counts.states += 1;
    this.track("selectorMedian", Math.abs(geometry.median - state.selector_median) / state.selector_median);
    this.track("kernelMedian", Math.abs(space.medianDistance - state.kernel_median) / state.kernel_median);
    const factors = new PosteriorView(posteriorFromFactors(space, state), this.roots);
    this.scores(state, factors);
    this.choices(state, factors, "factors");
    const model = new GpModel(space, { evidence: "ep" }).restore(state.comparisons);
    this.track("modelMean", maxRelative(model.posterior.mean, decode(state.mean)));
    this.choices(state, new PosteriorView(model, this.roots), "model");
  }

  scores(state, view) {
    const { n } = view;
    const C = view.covariance();
    const sub = state.covariance.voices;
    const block = sub.flatMap(i => sub.map(j => C[i * n + j]));
    this.track("covariance", maxRelative(block, decode(state.covariance.block)));
    this.track("diag", maxRelative(view.diag(), decode(state.covariance.diag)));
    const { z0, z, f } = state.sample;
    this.track("sample", maxRelative(view.drawFromNormals(decode(z0), decode(z)), decode(f)));

    const history = new History(n, state.comparisons.map(([i, j]) => [i, j]));
    const variance = view.pairVariances();
    const { bald: reference } = state;
    const js = { variance: [], bound: [], score: [] };
    for (const [i, j] of reference.pairs) {
      const v = variance[history.pairIndex(i, j)];
      js.variance.push(v);
      js.bound.push(baldBound(v, view.lapse));
      js.score.push(bald(view.mean[i] - view.mean[j], v, view.lapse));
    }
    this.track("baldVariance", maxRelative(js.variance, reference.variance));
    this.track("baldBound", maxRelative(js.bound, reference.bound));
    this.track("baldScore", maxRelative(js.score, reference.score));
    for (const maxvar of state.maxvar) {
      const d = view.diag();
      const values = decode(maxvar.variance);
      const mine = maxvar.pairs.map(([a, b]) => (history.wasAsked(a, b) ? -Infinity : (d[a] + d[b]) - 2 * C[a * n + b]));
      this.track("maxvarVariance", maxRelativeFinite(mine, values));
    }
    const allowed = history.partners(state.ucb.leader);
    this.track("differenceUcb", maxRelativeFinite(differenceUcb(view, state.ucb.leader, state.ucb.beta, allowed),
      decode(state.ucb.difference)));
  }

  choices(state, view, kind) {
    const { n } = view;
    const where = `${state.label} [${kind}]`;
    const pairs = state.comparisons.map(([i, j]) => [i, j]);
    const history = new History(n, pairs);

    const best = baldPair(view, history);
    const { call } = state.bald;
    const order = call.uniforms[0] < 0.5;
    const bald = best && (order ? best.pair : [best.pair[1], best.pair[0]]);
    this.expect(`${where} bald`, same(bald, call.pair), `${JSON.stringify(bald)} vs ${JSON.stringify(call.pair)}`);
    if (best) this.track("baldScore", maxRelative([best.score], [state.bald.best_score]));

    for (const maxvar of state.maxvar) {
      const pool = Array.from(maxvarPool(view, maxvar.top_fraction, maxvar.beta));
      this.expect(`${where} maxvar ${maxvar.top_fraction}/${maxvar.beta} pool`, same(pool, maxvar.pool), "pool differs");
      const result = maxvarPair(view, history, { top_fraction: maxvar.top_fraction, beta: maxvar.beta });
      this.expect(`${where} maxvar ${maxvar.top_fraction}/${maxvar.beta}`, same(result.pair, maxvar.call.pair),
        `${JSON.stringify(result.pair)} vs ${JSON.stringify(maxvar.call.pair)}`);
    }
    const ucb = ucbPair(view, history, state.ucb.beta);
    this.expect(`${where} ucb`, same(ucb, state.ucb.call.pair), `${JSON.stringify(ucb)} vs ${JSON.stringify(state.ucb.call.pair)}`);

    for (const [k, modes] of state.modes.entries()) {
      const found = areas(modes.winners, view.mean, this.geometry, modes.knobs.radius * this.geometry.median);
      this.expect(`${where} modes ${k} areas`, same(found.reps, modes.reps) && same(found.mass, modes.mass),
        `reps ${JSON.stringify(found.reps)} vs ${JSON.stringify(modes.reps)}`);
      const result = modesFromWinners(view, history, this.geometry, modes.winners, modes.knobs);
      const via = modes.trace.length ? modes.trace[modes.trace.length - 1] : "areas";
      this.expect(`${where} modes ${k}`, same(result.pair, modes.pair) && result.via === via,
        `${JSON.stringify(result.pair)} via ${result.via} vs ${JSON.stringify(modes.pair)} via ${via}`);
    }

    for (const [k, topTwo] of state.top_two.entries()) {
      const random = replay(topTwo, n);
      const pair = topTwoPair(history, random, { beta: topTwo.beta, temperature: topTwo.temperature });
      const ended = topTwo.trace.includes("random");
      const consumed = random.used.uniforms === topTwo.uniforms.length && random.used.draws === topTwo.draws.length;
      this.expect(`${where} top-two ${k} (beta ${topTwo.beta})`, (ended ? pair === null : same(pair, topTwo.pair)) && consumed,
        `${JSON.stringify(pair)} vs ${JSON.stringify(topTwo.pair)}, used ${JSON.stringify(random.used)}`);
    }

    {
      const random = replay(state.coverage, n);
      let pair = coveragePair(history, random);
      if (pair && random.uniform() >= 0.5) pair = [pair[1], pair[0]];
      this.expect(`${where} coverage`, same(pair, state.coverage.pair) && random.used.extra === 0
        && random.used.uniforms === state.coverage.uniforms.length,
      `${JSON.stringify(pair)} vs ${JSON.stringify(state.coverage.pair)}`);
    }

    for (const call of state.next_pair) {
      const random = replay(call, n);
      const result = choosePair({
        strategy: this.strategies[call.strategy], view, history: new History(n, pairs), random,
        geometry: this.geometry, trial: call.trial,
      });
      const label = `${where} ${call.strategy} seed ${call.seed}`;
      const via = expectedVia(call.trace);
      const consumedAll = random.used.uniforms === call.uniforms.length
        && random.used.draws === (call.winners ?? call.draws).length;
      if (via === "random") {
        this.counts.randomPairs += 1;
        const valid = result && !history.wasAsked(...result.pair) && result.pair[0] !== result.pair[1];
        this.expect(label, result?.rule === call.trace[0] && result.via === "random" && valid && consumedAll,
          `${JSON.stringify(result)} vs trace ${call.trace}`);
      } else {
        this.expect(label, result?.rule === call.trace[0] && result.via === via && same(result.pair, call.pair)
          && consumedAll && random.used.extra === 0,
        `${JSON.stringify(result)} vs ${JSON.stringify(call.pair)} trace ${call.trace}, used ${JSON.stringify(random.used)}`);
      }
    }

    if (!state.mean_ties) {
      this.counts.shortlists += 1;
      const lists = shortlists(view.mean, this.geometry, this.space.medianDistance);
      for (const [name, expected] of Object.entries(state.shortlists)) {
        this.expect(`${where} shortlist ${name}`, same(lists[name], expected),
          `${JSON.stringify(lists[name])} vs ${JSON.stringify(expected)}`);
      }
    }
  }
}
