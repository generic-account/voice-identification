// Shared by tests/gp.test.mjs and scripts/check_gp_parity.mjs: replay a Python reference case
// (bench/export_parity.py) through web/gp.mjs and measure the differences.
import { GpModel, GpSpace } from "../web/gp.mjs";

export const TOLERANCE = 1e-7;

// Largest |js − py| / max(|py|, 1e-6 · max|py|): relative, with a floor for values near zero.
export function maxRelative(js, py) {
  let scale = 0;
  for (const value of py) scale = Math.max(scale, Math.abs(value));
  const floor = Math.max(1e-6 * scale, 1e-300);
  let worst = 0;
  for (let i = 0; i < py.length; i++) {
    const error = Math.abs(js[i] - py[i]) / Math.max(Math.abs(py[i]), floor);
    worst = Math.max(worst, Number.isNaN(error) ? Infinity : error);
  }
  return worst;
}

export function maxAbsolute(js, py) {
  if (js.length !== py.length) return Infinity;
  let worst = 0;
  for (let i = 0; i < py.length; i++) {
    const error = Math.abs(js[i] - py[i]);
    worst = Math.max(worst, Number.isFinite(error) ? error : Infinity);
  }
  return worst;
}

export function sameHyper(js, py) {
  const keys = Object.keys(py).sort();
  return JSON.stringify(Object.keys(js).sort()) === JSON.stringify(keys) && keys.every(key => js[key] === py[key]);
}

export function spaceFromRows(rows) {
  return new GpSpace(rows.map(row => Float64Array.from(row)));
}

// Replay one case. Returns the worst errors and every mismatch that must be exact.
export function compareCase(space, testCase) {
  const options = testCase.options;
  const model = new GpModel(space, options);
  const errors = { mean: 0, pairVariance: 0, choiceProbability: 0, covariance: 0, evidence: 0, candidates: 0 };
  const mismatches = [];
  let meanAbsolute = 0;
  const [pf, ps] = testCase.pairs;
  const sub = testCase.covariance_voices;
  const byT = new Map(testCase.checkpoints.map(point => [point.T, point]));
  testCase.comparisons.forEach(([first, second, chose], i) => {
    model.add(first, second, chose);
    const point = byT.get(i + 1);
    if (!point) return;
    const where = `${testCase.name} T=${point.T}`;
    const post = model.posterior;
    const trackHyper = (name, actual, expected) => {
      const keys = Object.keys(expected).sort();
      if (!actual || JSON.stringify(Object.keys(actual).sort()) !== JSON.stringify(keys)) {
        mismatches.push(`${where}: ${name} keys differ`);
        return;
      }
      errors[name] = Math.max(errors[name] ?? 0,
        ...keys.map(key => maxRelative([actual[key]], [expected[key]])));
    };
    if (options.learn_mix) trackHyper("hyper", model.hyper, point.hyper);
    else if (!sameHyper(model.hyper, point.hyper)) {
      mismatches.push(`${where}: hyper ${JSON.stringify(model.hyper)} vs ${JSON.stringify(point.hyper)}`);
    }
    if (model.lapse !== point.lapse) mismatches.push(`${where}: lapse ${model.lapse} vs ${point.lapse}`);
    if (model.evidenceFallbacks !== point.evidence_fallbacks) {
      mismatches.push(`${where}: fallbacks ${model.evidenceFallbacks} vs ${point.evidence_fallbacks}`);
    }
    if (post.fellBack !== point.fell_back) mismatches.push(`${where}: posterior fallback differs`);
    const track = (name, js, py) => {
      errors[name] = Math.max(errors[name], maxRelative(js, py));
    };
    track("mean", post.mean, point.mean);
    meanAbsolute = Math.max(meanAbsolute, maxAbsolute(post.mean, point.mean));
    track("pairVariance", post.pairVariance(pf, ps), point.pair_variance);
    track("choiceProbability", post.choiceProbability(pf, ps), point.choice_probability);
    track("covariance", post.covariance(sub), point.covariance.flat());
    track("evidence", [post.evidence], [point.evidence]);
    const refitAt = point.T - (options.refit_lag ?? 0);
    const scored = byT.get(refitAt);
    if (scored?.refit) {
      if (scored.mix) {
        const search = model.lastRefit?.searchState;
        if (!search || !sameHyper(search.seed, scored.mix.seed)) mismatches.push(`${where}: discrete seed differs`);
        trackHyper("optimum", search?.optimum, scored.mix.optimum);
        return;
      }
      const candidates = model.lastRefit?.T === refitAt ? model.lastRefit.candidates : [];
      if (candidates.length !== scored.candidates.length) {
        mismatches.push(`${where}: ${candidates.length} candidates vs ${scored.candidates.length}`);
        return;
      }
      candidates.forEach((candidate, k) => {
        const reference = scored.candidates[k];
        if (!sameHyper(candidate.hyper, reference.hyper)) {
          mismatches.push(`${where}: candidate ${k} is ${JSON.stringify(candidate.hyper)}`);
        }
        if (candidate.fellBack !== reference.fell_back) mismatches.push(`${where}: candidate ${k} fallback differs`);
        if (candidate.method !== reference.method) mismatches.push(`${where}: candidate ${k} evidence method differs`);
      });
      track("candidates", candidates.map(c => c.evidence), scored.candidates.map(c => c.evidence));
    }
  });
  if (testCase.refit_applications) {
    const applications = model.refitApplications.map(({ refitAt, appliedAt }) => (
      { refit_at: refitAt, applied_at: appliedAt }
    ));
    if (JSON.stringify(applications) !== JSON.stringify(testCase.refit_applications)) {
      mismatches.push(`${testCase.name}: refit application counts differ`);
    }
  }
  return { name: testCase.name, errors, mismatches, meanAbsolute, checkpoints: testCase.checkpoints.length };
}
