// Gaussian-process preference model: a browser port of the "gp" family in bench/model.py.
//
// What is ported (see bench/model.py for the reference and the maths):
// - Kernels: unit Matérn 5/2 over the centered components, with lengths as multiples of the
//   median pairwise distance, plus a linear part (LINEAR_SHARE) and a per-voice nugget, times
//   scale². The shape grid is LENGTHS × NUGGETS, and the scales are SCALES.
// - Likelihood: P(first chosen) = lapse/2 + (1 − lapse)·Φ(f_first − f_second), with stable
//   log-normal tails for lapse 0.
// - Laplace inference in the space of compared differences. Mode fitting follows the optional
//   ("fast") path: a damped Newton step with a positive curvature floor and warm starts.
//   Predictions use Fisher information.
// - Evidence: "fisher" or "hessian" (the signed observed curvature of _ObservedFactor). A refit
//   candidate whose observed mode precision is not positive definite falls back to Fisher evidence
//   and ranks last (FALLBACK_PENALTY).
// - Refits at REFIT_AT over the discrete grid (shapes × scales, and LAPSES when lapse = "fit"),
//   choosing by argmax (Model._refit_options, discrete path).
//
// Not ported yet: the pilot's legacy path (Model(kernels, "gp") with no options), BMA, ARD,
// learn_mix, additive kernels and raw inputs. Each has a marked extension point below.
//
// Cost: an update is O(n·T + T³), and a refit is O(m² + n·T + candidates · T³), where m is the
// number of compared voices. No n × n matrix is ever stored. Kernel entries are computed from
// the n × d inputs when needed, and pair variances use a lazily built n × T factor, as in Python.

export const MODEL_LAPSE = 0.04;
export const LINEAR_SHARE = 0.2;
export const SCALES = Object.freeze([0.5, 1.0, 2.0, 4.0]);
export const LAPSES = Object.freeze([0.0, 0.02, 0.04, 0.08, 0.15]);
export const NUGGETS = Object.freeze([0.1, 0.35]);
export const LENGTHS = Object.freeze([0.35, 0.7, 1.4]);
export const FALLBACK_PENALTY = 1e9;
export const REFIT_AT = Object.freeze(new Set([10, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250, 300, 350, 400]));
export const DEFAULT_HYPER = Object.freeze({ scale: 1.0, length: 0.7, nugget: 0.1 });

const SQRT5 = Math.sqrt(5);
const SQRT1_2 = Math.SQRT1_2;
const SQRT_2PI = Math.sqrt(2 * Math.PI);
const LOG_SQRT_2PI = Math.log(SQRT_2PI);
const LOG2 = Math.log(2);
const MIN_LAPSE = 2.2250738585072014e-308;      // np.finfo(float).tiny
const EPSILON = Number.EPSILON;
const PROBABILITY_LIMITS = [5e-324, 1 - EPSILON / 2];  // nextafter(0, 1), nextafter(1, 0)

// ---- special functions ------------------------------------------------------------------------
// scipy.special.ndtr is the Cephes ndtr; log_ndtr uses the Faddeeva erfc/erfcx.

const ERF_T = [9.60497373987051638749e0, 9.00260197203842689217e1, 2.23200534594684319226e3,
  7.00332514112805075473e3, 5.55923013010394962768e4];
const ERF_U = [3.35617141647503099647e1, 5.21357949780152679795e2, 4.59432382970980127987e3,
  2.26290000613890934246e4, 4.92673942608635921086e4];
const ERFC_P = [2.46196981473530512524e-10, 5.64189564831068821977e-1, 7.46321056442269912687e0,
  4.86371970985681366614e1, 1.96520832956077098242e2, 5.26445194995477358631e2,
  9.34528527171957607540e2, 1.02755188689515710272e3, 5.57535335369399327526e2];
const ERFC_Q = [1.32281951154744992508e1, 8.67072140885989742329e1, 3.54937778887819891062e2,
  9.75708501743205489753e2, 1.82390916687909736289e3, 2.24633760818710981792e3,
  1.65666309194161350182e3, 5.57535340817727675546e2];
const ERFC_R = [5.64189583547755073984e-1, 1.27536670759978104416e0, 5.01905042251180477414e0,
  6.16021097993053585195e0, 7.40974269950448939160e0, 2.97886665372100240670e0];
const ERFC_S = [2.26052863220117276590e0, 9.39603524938001434673e0, 1.20489539808096656605e1,
  1.70814450747565897222e1, 9.60896809063285878198e0, 3.36907645100081516050e0];
const MAXLOG = 7.09782712893383996843e2;

function polevl(x, coef) {
  let ans = coef[0];
  for (let i = 1; i < coef.length; i++) ans = ans * x + coef[i];
  return ans;
}

function p1evl(x, coef) {
  let ans = x + coef[0];
  for (let i = 1; i < coef.length; i++) ans = ans * x + coef[i];
  return ans;
}

export function erf(x) {
  if (Number.isNaN(x)) return NaN;
  if (Math.abs(x) > 1) return 1 - erfc(x);
  const z = x * x;
  return x * polevl(z, ERF_T) / p1evl(z, ERF_U);
}

export function erfc(a) {
  if (Number.isNaN(a)) return NaN;
  const x = Math.abs(a);
  if (x < 1) return 1 - erf(a);
  const z = -a * a;
  if (z < -MAXLOG) return a < 0 ? 2 : 0;
  const e = Math.exp(z);
  const p = x < 8 ? polevl(x, ERFC_P) : polevl(x, ERFC_R);
  const q = x < 8 ? p1evl(x, ERFC_Q) : p1evl(x, ERFC_S);
  let y = e * p / q;
  if (a < 0) y = 2 - y;
  return y;
}

// Scaled complementary error function exp(x²)·erfc(x), for x ≥ 0.
function erfcxPositive(x) {
  if (x < 8) {
    // Cephes erfc with the exp(-x²) factor left out.
    if (x < 1) return Math.exp(x * x) * (1 - erf(x));
    return polevl(x, ERFC_P) / p1evl(x, ERFC_Q);
  }
  if (x < 1e8) return polevl(x, ERFC_R) / p1evl(x, ERFC_S);
  return 1 / (x * Math.sqrt(Math.PI));
}

export function ndtr(a) {
  if (Number.isNaN(a)) return NaN;
  const x = a * SQRT1_2;
  const z = Math.abs(x);
  if (z < SQRT1_2) return 0.5 + 0.5 * erf(x);
  const y = 0.5 * erfc(z);
  return x > 0 ? 1 - y : y;
}

export function logNdtr(a) {
  const t = a * SQRT1_2;
  if (a < -1) return Math.log(erfcxPositive(-t) / 2) - t * t;
  return Math.log1p(-erfc(t) / 2);
}

// ---- dense linear algebra on row-major Float64Array ------------------------------------------

export class LinAlgError extends Error {}

// Lower Cholesky factor of a symmetric matrix (lower triangle read). Throws when not PD,
// with the same test as LAPACK dpotrf (a pivot that is not positive, or NaN).
export function cholesky(A, n) {
  const L = new Float64Array(n * n);
  for (let j = 0; j < n; j++) {
    const rj = j * n;
    let d = A[rj + j];
    for (let k = 0; k < j; k++) d -= L[rj + k] * L[rj + k];
    if (!(d > 0)) throw new LinAlgError(`matrix is not positive definite (pivot ${j})`);
    const ljj = Math.sqrt(d);
    L[rj + j] = ljj;
    for (let i = j + 1; i < n; i++) {
      const ri = i * n;
      let s = A[ri + j];
      for (let k = 0; k < j; k++) s -= L[ri + k] * L[rj + k];
      L[ri + j] = s / ljj;
    }
  }
  return L;
}

// Solve L x = b in place (L lower, n × n).
export function forwardSolve(L, n, b) {
  for (let i = 0; i < n; i++) {
    const ri = i * n;
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[ri + k] * b[k];
    b[i] = s / L[ri + i];
  }
  return b;
}

// Solve Lᵀ x = b in place.
export function backSolve(L, n, b) {
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    for (let k = i + 1; k < n; k++) s -= L[k * n + i] * b[k];
    b[i] = s / L[i * n + i];
  }
  return b;
}

export function choSolve(L, n, b) {
  return backSolve(L, n, forwardSolve(L, n, Float64Array.from(b)));
}

export function matVec(A, n, x, out = new Float64Array(n)) {
  for (let i = 0; i < n; i++) {
    const ri = i * n;
    let s = 0;
    for (let k = 0; k < n; k++) s += A[ri + k] * x[k];
    out[i] = s;
  }
  return out;
}

function dot(x, y, n = x.length) {
  let s = 0;
  for (let i = 0; i < n; i++) s += x[i] * y[i];
  return s;
}

function sumLogDiagonal(L, n) {
  let s = 0;
  for (let i = 0; i < n; i++) s += Math.log(L[i * n + i]);
  return s;
}

// I + diag(root) Kg diag(root), as in _fisher_factor.
function whitened(Kg, T, root) {
  const M = new Float64Array(T * T);
  for (let i = 0; i < T; i++) {
    for (let j = 0; j < T; j++) M[i * T + j] = root[i] * Kg[i * T + j] * root[j];
    M[i * T + i] += 1;
  }
  return M;
}

// ---- likelihood -------------------------------------------------------------------------------

// log p, its gradient in g, and Fisher information, for choices y = ±1 (likelihood_terms).
export function likelihoodTerms(g, y, lapse) {
  const T = g.length;
  const gradient = new Float64Array(T);
  const fisher = new Float64Array(T);
  let logP = 0;
  if (lapse !== MODEL_LAPSE) {
    for (let i = 0; i < T; i++) {
      const [logp, logq, slopeOverP, slopeOverQ] = choiceTerms(g[i], lapse);
      gradient[i] = y[i] > 0 ? slopeOverP : -slopeOverQ;
      fisher[i] = slopeOverP * slopeOverQ;
      logP += y[i] > 0 ? logp : logq;
    }
    return { logP, gradient, fisher };
  }
  // The pilot's arithmetic for the default lapse.
  for (let i = 0; i < T; i++) {
    const gi = g[i];
    const pFirst = lapse / 2 + (1 - lapse) * ndtr(gi);
    const pObserved = y[i] > 0 ? pFirst : 1 - pFirst;
    const slope = (1 - lapse) * Math.exp(-0.5 * gi * gi) / SQRT_2PI;
    gradient[i] = y[i] * slope / pObserved;
    fisher[i] = slope * slope / (pFirst * (1 - pFirst));
    logP += Math.log(pObserved);
  }
  return { logP, gradient, fisher };
}

// Log probabilities and unsigned slope ratios of the two outcomes (_choice_terms).
function choiceTerms(g, lapse) {
  if (lapse === 0) {
    const logp = logNdtr(g);
    const logq = logNdtr(-g);
    const logSlope = -0.5 * g * g - LOG_SQRT_2PI;
    return [logp, logq, Math.exp(logSlope - logp), Math.exp(logSlope - logq)];
  }
  const p = lapse / 2 + (1 - lapse) * ndtr(g);
  const q = lapse === MODEL_LAPSE ? 1 - p : lapse / 2 + (1 - lapse) * ndtr(-g);
  const slope = (1 - lapse) * Math.exp(-0.5 * g * g) / SQRT_2PI;
  return [Math.log(p), Math.log(q), slope / p, slope / q];
}

function logLikelihood(g, y, lapse) {
  return likelihoodTerms(g, y, lapse).logP;
}

// ---- Laplace ----------------------------------------------------------------------------------

// Maximize the log posterior in a = Kg⁻¹ g (_fit_mode). fast = the optional models' path:
// cold-start guard, positive curvature floor, convergence on the stationarity residual.
export function fitMode(Kg, y, warm, lapse, fast = true) {
  const T = y.length;
  let a = new Float64Array(T);
  if (warm) a.set(warm.length > T ? warm.subarray(0, T) : warm);  // new pairs start with no pull
  let g = matVec(Kg, T, a);
  let objective = -Infinity;
  if (fast) {
    objective = -0.5 * dot(a, g) + logLikelihood(g, y, lapse);
    const cold = -T * LOG2;
    if (objective < cold) {
      a.fill(0);
      g.fill(0);
      objective = cold;
    }
  }
  const scratch = new Float64Array(T);
  for (let iteration = 0; iteration < (fast ? 80 : 40); iteration++) {
    const terms = likelihoodTerms(g, y, lapse);
    const gradient = terms.gradient;
    let fisher = terms.fisher;
    if (fast) {
      matVec(Kg, T, gradient, scratch);
      let residual = 0;
      for (let i = 0; i < T; i++) residual = Math.max(residual, Math.abs(scratch[i] - g[i]));
      if (residual < 1e-8) break;
      const floored = new Float64Array(T);
      for (let i = 0; i < T; i++) floored[i] = Math.max(gradient[i] * (g[i] + gradient[i]), 0.05 * fisher[i]);
      fisher = floored;
    }
    const root = fisher.map(Math.sqrt);
    const L = cholesky(whitened(Kg, T, root), T);
    const b = new Float64Array(T);
    for (let i = 0; i < T; i++) b[i] = fisher[i] * g[i] + gradient[i];
    const Kb = matVec(Kg, T, b);
    for (let i = 0; i < T; i++) Kb[i] *= root[i];
    forwardSolve(L, T, Kb);
    backSolve(L, T, Kb);
    const aNew = new Float64Array(T);
    for (let i = 0; i < T; i++) aNew[i] = b[i] - root[i] * Kb[i];
    let step = 1.0;
    let aTry;
    let gTry;
    let value;
    for (;;) {  // halve the step until the objective does not fall
      aTry = new Float64Array(T);
      for (let i = 0; i < T; i++) aTry[i] = a[i] + step * (aNew[i] - a[i]);
      gTry = matVec(Kg, T, aTry);
      value = -0.5 * dot(aTry, gTry) + logLikelihood(gTry, y, lapse);
      if (value >= objective - 1e-10 || step < 1e-3) break;
      step /= 2;
    }
    if (fast && value < objective - 1e-10) break;
    let change = 0;
    for (let i = 0; i < T; i++) change = Math.max(change, Math.abs(gTry[i] - g[i]));
    a = aTry;
    g = gTry;
    objective = value;
    if (!fast && change < 1e-6) break;
  }
  const { logP, gradient, fisher } = likelihoodTerms(g, y, lapse);
  return { a, g, logP, gradient, fisher };
}

export function fisherFactor(Kg, T, fisher) {
  const root = fisher.map(Math.sqrt);
  return { root, L: cholesky(whitened(Kg, T, root), T) };
}

// Half log det(I + Kg H) for a signed curvature H, or a LinAlgError when the whitened mode
// precision is not PD (_ObservedFactor). With S = sqrt|H| and J = sign(H), the positive block
// of J + S Kg S is PD; the Schur complement of the negative block must be negative definite.
export function observedHalfLogdet(Kg, T, curvature) {
  const root = curvature.map(c => Math.sqrt(Math.abs(c)));
  const negative = [];
  const positive = [];
  for (let i = 0; i < T; i++) (curvature[i] < 0 ? negative : positive).push(i);
  const signed = (i, j) => root[i] * Kg[i * T + j] * root[j];
  if (!negative.length) return sumLogDiagonal(cholesky(whitened(Kg, T, root), T), T);
  const p = positive.length;
  const q = negative.length;
  const A = new Float64Array(p * p);
  for (let i = 0; i < p; i++) {
    for (let j = 0; j < p; j++) A[i * p + j] = signed(positive[i], positive[j]);
    A[i * p + i] += 1;
  }
  const L = cholesky(A, p);
  // cross = L⁻¹ signed[pos, neg], stored column by column (one column per negative index).
  const cross = negative.map(n => {
    const column = new Float64Array(p);
    for (let i = 0; i < p; i++) column[i] = signed(positive[i], n);
    return forwardSolve(L, p, column);
  });
  const schur = new Float64Array(q * q);
  for (let i = 0; i < q; i++) {
    for (let j = 0; j < q; j++) {
      schur[i * q + j] = ((i === j ? 1 : 0) - signed(negative[i], negative[j])) + dot(cross[i], cross[j]);
    }
  }
  const C = cholesky(schur, q);
  return sumLogDiagonal(L, p) + sumLogDiagonal(C, q);
}

// Evidence at a fitted mode (_evidence_at_mode). Returns { evidence, fellBack }.
export function evidenceAtMode(Kg, fit, evidence, factor = null) {
  const T = fit.a.length;
  const modeValue = -0.5 * dot(fit.a, fit.g) + fit.logP;
  if (evidence === "hessian") {
    const curvature = new Float64Array(T);
    for (let i = 0; i < T; i++) curvature[i] = fit.gradient[i] * (fit.g[i] + fit.gradient[i]);
    try {
      return { evidence: modeValue - observedHalfLogdet(Kg, T, curvature), fellBack: false };
    } catch (error) {
      if (!(error instanceof LinAlgError)) throw error;
    }
  }
  const { L } = factor ?? fisherFactor(Kg, T, fit.fisher);
  return { evidence: modeValue - sumLogDiagonal(L, T), fellBack: evidence === "hessian" };
}

// Fitted mode, Fisher factors for prediction and the selected evidence (laplace).
export function laplace(Kg, y, warm, lapse, { fast = true, evidence = "fisher" } = {}) {
  if (evidence !== "hessian" && evidence !== "fisher") throw new Error(`unknown evidence ${evidence}`);
  const fit = fitMode(Kg, y, warm, lapse, fast || evidence === "hessian");
  const T = y.length;
  const factor = fisherFactor(Kg, T, fit.fisher);
  const scored = evidenceAtMode(Kg, fit, evidence, factor);
  return { ...fit, root: factor.root, L: factor.L, evidence: scored.evidence, fellBack: scored.fellBack };
}

// ---- inputs and kernels -----------------------------------------------------------------------

// The pool's model inputs: centered components, plus the scalars that set the kernel units
// (Kernels.__init__ and Block for "pc10"). Kernel entries are computed on demand.
//
// Extension point (raw inputs, "pc10+raw", ARD, additive): add further blocks with their own
// centered x, linear normalizer and median distance, and let unitEntry/unitBlock combine them
// with block weights the way Model._unit does.
export class GpSpace {
  constructor(pcs, n = pcs.length, d = undefined) {
    // pcs: array of rows, or a row-major Float64Array with n and d given.
    if (!(pcs instanceof Float64Array)) {
      d = pcs[0].length;
      const flat = new Float64Array(n * d);
      pcs.forEach((row, i) => flat.set(row, i * d));
      pcs = flat;
    }
    if (!(n >= 2) || !(d >= 1) || pcs.length !== n * d) throw new Error("need at least two voices");
    this.n = n;
    this.d = d;
    const x = new Float64Array(n * d);
    for (let k = 0; k < d; k++) {
      let mean = 0;
      for (let i = 0; i < n; i++) mean += pcs[i * d + k];
      mean /= n;
      for (let i = 0; i < n; i++) x[i * d + k] = pcs[i * d + k] - mean;
    }
    this.x = x;
    this.squared = new Float64Array(n);
    let trace = 0;
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let k = 0; k < d; k++) s += x[i * d + k] * x[i * d + k];
      this.squared[i] = s;
      trace += s;
    }
    this.trace = trace;
    // Median of the n(n-1)/2 pairwise distances, as np.median.
    const distances = new Float64Array(n * (n - 1) / 2);
    let at = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) distances[at++] = this.distance(i, j);
    distances.sort();
    const half = distances.length >> 1;
    let median = distances.length % 2 ? distances[half] : (distances[half - 1] + distances[half]) / 2;
    if (median === 0) median = 1.0;
    this.medianDistance = median;
    this.lengths = LENGTHS;
  }

  innerProduct(i, j) {
    const d = this.d;
    const x = this.x;
    let s = 0;
    for (let k = 0; k < d; k++) s += x[i * d + k] * x[j * d + k];
    return s;
  }

  // As squared_distances: |xi|² + |xj|² − 2 xi·xj, floored at 0.
  distance(i, j) {
    return Math.sqrt(Math.max(this.squared[i] + this.squared[j] - 2 * this.innerProduct(i, j), 0));
  }

  linear(i, j) {
    return this.innerProduct(i, j) / this.trace * this.n;  // average diagonal 1
  }

  // Unit-scale kernel weights for a gp setting (Model._unit, one block, no additive part).
  static weights(hyper) {
    const wNugget = hyper.nugget;
    const wLinear = hyper.linear ?? LINEAR_SHARE;
    return { wMatern: 1 - wNugget - wLinear - 0.0, wLinear, wNugget,
      length: hyper.length, scale2: hyper.scale ** 2 };
  }

  unitFrom(distance, linear, same, w, lengthDistance) {
    const r = SQRT5 * distance / lengthDistance;
    const matern = (1 + r + r * r / 3) * Math.exp(-r);
    const value = w.wMatern * matern + w.wLinear * linear;
    return same ? value + w.wNugget : value;
  }

  unitEntry(i, j, w) {
    return this.unitFrom(this.distance(i, j), this.linear(i, j), i === j, w, w.length * this.medianDistance);
  }

  // Prior covariance column K[:, j] for the setting `w`.
  kernelColumn(j, w, out = new Float64Array(this.n)) {
    const lengthDistance = w.length * this.medianDistance;
    for (let i = 0; i < this.n; i++) {
      out[i] = w.scale2 * this.unitFrom(this.distance(i, j), this.linear(i, j), i === j, w, lengthDistance);
    }
    return out;
  }

  kernelEntry(i, j, w) {
    return w.scale2 * this.unitEntry(i, j, w);
  }
}

// ---- comparisons in compared-voice space (_Data) -------------------------------------------------

class CompareData {
  constructor(space, first, second) {
    const index = [...new Set([...first, ...second])].sort((p, q) => p - q);
    const position = new Map(index.map((voice, i) => [voice, i]));
    this.index = index;
    this.pf = first.map(v => position.get(v));
    this.ps = second.map(v => position.get(v));
    const m = index.length;
    // Distances and linear kernel among the compared voices, shared by every grid setting.
    this.distance = new Float64Array(m * m);
    this.linear = new Float64Array(m * m);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < m; j++) {
        this.distance[i * m + j] = space.distance(index[i], index[j]);
        this.linear[i * m + j] = space.linear(index[i], index[j]);
      }
    }
    this.space = space;
  }

  // P U Pᵀ for the unit kernel U on the compared voices: covariance of compared differences.
  unitDifferences(w) {
    const m = this.index.length;
    const T = this.pf.length;
    const lengthDistance = w.length * this.space.medianDistance;
    const U = new Float64Array(m * m);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < m; j++) {
        U[i * m + j] = this.space.unitFrom(this.distance[i * m + j], this.linear[i * m + j], i === j, w, lengthDistance);
      }
    }
    const UA = new Float64Array(m * T);   // U[:, pf] − U[:, ps]
    for (let i = 0; i < m; i++) {
      for (let t = 0; t < T; t++) UA[i * T + t] = U[i * m + this.pf[t]] - U[i * m + this.ps[t]];
    }
    const Kg = new Float64Array(T * T);   // UA[pf] − UA[ps]
    for (let t = 0; t < T; t++) {
      const f = this.pf[t] * T;
      const s = this.ps[t] * T;
      for (let u = 0; u < T; u++) Kg[t * T + u] = UA[f + u] - UA[s + u];
    }
    return Kg;
  }
}

// ---- posterior --------------------------------------------------------------------------------

// Laplace posterior over all voices for one kernel setting (Posterior).
// KA is cov(f, compared differences), stored voice-major: KA[v * stride + t].
export class Posterior {
  constructor({ space, w, KA, stride, first, second, y, warm = null, lapse, evidence = "fisher" }) {
    this.space = space;
    this.w = w;
    this.KA = KA;
    this.stride = stride;
    this.first = first;
    this.second = second;
    this.lapse = lapse;
    this._V = null;
    const n = space.n;
    const T = y.length;
    this.T = T;
    if (T === 0) {
      this.mean = new Float64Array(n);
      this.a = new Float64Array(0);
      this.root = new Float64Array(0);
      this.L = new Float64Array(0);
      this.evidence = 0.0;
      this.fellBack = false;
      return;
    }
    const Kg = new Float64Array(T * T);   // KA[first] − KA[second]
    for (let t = 0; t < T; t++) {
      const f = first[t] * stride;
      const s = second[t] * stride;
      for (let u = 0; u < T; u++) Kg[t * T + u] = KA[f + u] - KA[s + u];
    }
    const fit = laplace(Kg, y, warm, lapse, { fast: true, evidence });
    this.a = fit.a;
    this.root = fit.root;
    this.L = fit.L;
    this.evidence = fit.evidence;
    this.fellBack = fit.fellBack;
    this.gradient = fit.gradient;
    this.mean = new Float64Array(n);
    for (let v = 0; v < n; v++) {
      const row = v * stride;
      let s = 0;
      for (let t = 0; t < T; t++) s += KA[row + t] * fit.gradient[t];
      this.mean[v] = s;
    }
  }

  // V[v] = L⁻¹ (root ⊙ KA[v]), voice-major n × T, built on first use: O(n·T²).
  get V() {
    if (this._V === null) {
      const { T, stride } = this;
      const n = this.space.n;
      const V = new Float64Array(n * T);
      for (let v = 0; v < n; v++) {
        const row = v * T;
        for (let t = 0; t < T; t++) {
          const rt = t * T;
          let s = this.root[t] * this.KA[v * stride + t];
          for (let k = 0; k < t; k++) s -= this.L[rt + k] * V[row + k];
          V[row + t] = s / this.L[rt + t];
        }
      }
      this._V = V;
    }
    return this._V;
  }

  // Posterior covariance of two voices.
  covarianceEntry(i, j) {
    const T = this.T;
    let s = this.space.kernelEntry(i, j, this.w);
    if (!T) return s;
    const V = this.V;
    let reduce = 0;
    for (let t = 0; t < T; t++) reduce += V[i * T + t] * V[j * T + t];
    return s - reduce;
  }

  // Var(f_first − f_second) for many pairs at once; floored at 1e-12 like Python.
  pairVariance(first, second) {
    const count = first.length;
    const out = new Float64Array(count);
    const T = this.T;
    const V = T ? this.V : null;
    for (let p = 0; p < count; p++) {
      const i = first[p];
      const j = second[p];
      const k = (this.space.kernelEntry(i, i, this.w) + this.space.kernelEntry(j, j, this.w))
        - 2 * this.space.kernelEntry(i, j, this.w);
      let reduce = 0;
      for (let t = 0; t < T; t++) {
        const d = V[i * T + t] - V[j * T + t];
        reduce += d * d;
      }
      out[p] = Math.max(k - reduce, 1e-12);
    }
    return out;
  }

  // Posterior covariance among `index` voices, row-major |index| × |index|.
  covariance(index) {
    const m = index.length;
    const out = new Float64Array(m * m);
    for (let a = 0; a < m; a++) {
      for (let b = 0; b <= a; b++) {
        out[a * m + b] = out[b * m + a] = this.covarianceEntry(index[a], index[b]);
      }
    }
    return out;
  }

  // Predicted P(first chosen), averaging over the posterior.
  choiceProbability(first, second) {
    const variance = this.pairVariance(first, second);
    return variance.map((v, p) => {
      const m = this.mean[first[p]] - this.mean[second[p]];
      let probability = this.lapse / 2 + (1 - this.lapse) * ndtr(m / Math.sqrt(1 + v));
      if (this.lapse < EPSILON) probability = Math.min(Math.max(probability, PROBABILITY_LIMITS[0]), PROBABILITY_LIMITS[1]);
      return probability;
    });
  }

  // Joint posterior draws of f over `index` voices: count Float64Arrays, mean + chol(C) z.
  // Jitter grows from 1e-10 × mean variance until the factor exists (draws are for rules,
  // not for parity). Cost O(m²·T + m³ + count·m²).
  draws(index, count, rng) {
    const m = index.length;
    const C = this.covariance(index);
    let scale = 0;
    for (let i = 0; i < m; i++) scale += C[i * m + i];
    scale = Math.max(scale / Math.max(m, 1), 1e-12);
    let L = null;
    for (let jitter = 1e-10 * scale; L === null; jitter *= 10) {
      const A = Float64Array.from(C);
      for (let i = 0; i < m; i++) A[i * m + i] += jitter;
      try {
        L = cholesky(A, m);
      } catch (error) {
        if (!(error instanceof LinAlgError) || jitter > scale) throw error;
      }
    }
    const out = [];
    for (let c = 0; c < count; c++) {
      const z = new Float64Array(m);
      for (let i = 0; i < m; i++) z[i] = rng.normal();
      const f = new Float64Array(m);
      for (let i = 0; i < m; i++) {
        let s = this.mean[index[i]];
        for (let k = 0; k <= i; k++) s += L[i * m + k] * z[k];
        f[i] = s;
      }
      out.push(f);
    }
    return out;
  }
}

// ---- model ------------------------------------------------------------------------------------

function validLapse(value) {
  return typeof value === "number" && (value === 0 || (MIN_LAPSE <= value && value <= 1));
}

const hyperKey = hyper => JSON.stringify(Object.keys(hyper).sort().map(name => [name, hyper[name]]));

// Refit the gp kernel by evidence as comparisons arrive (Model with options, discrete path).
//
// options: lapse (number or "fit"), evidence ("hessian" or "fisher"; default "hessian" as in
// Python's optional models), lapses (the "fit" grid), average ("argmax" only for now).
export class GpModel {
  constructor(space, { lapse = MODEL_LAPSE, evidence = "hessian", lapses = LAPSES, average = "argmax",
    ard = false, learnMix = false, additive = false, inputs = "pc10" } = {}) {
    if (average !== "argmax") throw new Error("only average = 'argmax' is ported (BMA: see refit)");
    if (ard || learnMix || additive || inputs !== "pc10") {
      throw new Error("ard, learnMix, additive and non-pc10 inputs are not ported yet");
    }
    if (typeof lapse === "string" ? lapse !== "fit" : !validLapse(lapse)) throw new Error(`invalid lapse ${lapse}`);
    if (evidence !== "hessian" && evidence !== "fisher") throw new Error(`invalid evidence ${evidence}`);
    lapses = [...new Set(lapses)];
    if (!lapses.length || !lapses.every(validLapse)) throw new Error("lapses must supply valid lapses");
    this.space = space;
    this.options = { lapse, evidence, lapses, average };
    this.evidence = evidence;
    this.evidenceFallbacks = 0;
    this.first = [];
    this.second = [];
    this.y = [];
    this.lastRefit = null;
    let lapseNow = lapse === "fit" ? MODEL_LAPSE : lapse;
    if (lapse === "fit" && !lapses.includes(lapseNow)) lapseNow = lapses[0];
    this._lapseNow = lapseNow;
    this._setHyper({ ...DEFAULT_HYPER, lapse: lapseNow, linear: LINEAR_SHARE });
    this._capacity = 0;
    this.KA = new Float64Array(0);
    this.posterior = this._posterior(null, "fisher");
  }

  get lapse() {
    return this.posterior.lapse;
  }

  get T() {
    return this.y.length;
  }

  _setHyper(hyper) {
    this.hyper = { ...hyper };
    this.w = GpSpace.weights(hyper);
  }

  _ensureCapacity(T, copy) {
    if (T <= this._capacity) return;
    const capacity = Math.max(16, this._capacity * 2, T);
    const n = this.space.n;
    const next = new Float64Array(n * capacity);
    if (copy) {
      const old = this._capacity;
      for (let v = 0; v < n; v++) next.set(this.KA.subarray(v * old, v * old + old), v * capacity);
    }
    this.KA = next;
    this._capacity = capacity;
  }

  _setColumn(t, first, second, cache = null) {
    const n = this.space.n;
    const column = voice => {
      if (cache?.has(voice)) return cache.get(voice);
      const k = this.space.kernelColumn(voice, this.w);
      cache?.set(voice, k);
      return k;
    };
    const kf = column(first);
    const ks = column(second);
    const stride = this._capacity;
    for (let v = 0; v < n; v++) this.KA[v * stride + t] = kf[v] - ks[v];
  }

  _posterior(warm, evidence) {
    return new Posterior({
      space: this.space, w: this.w, KA: this.KA, stride: this._capacity,
      first: Int32Array.from(this.first), second: Int32Array.from(this.second),
      y: Float64Array.from(this.y), warm, lapse: this.hyper.lapse, evidence,
    });
  }

  // Record one comparison. chooseFirst: the first voice was chosen.
  add(first, second, choseFirst) {
    if (first === second) throw new Error("a comparison needs two different voices");
    this.first.push(first);
    this.second.push(second);
    this.y.push(choseFirst ? 1.0 : -1.0);
    if (REFIT_AT.has(this.y.length)) {
      this.refit();
      return;
    }
    this._update();
  }

  // One more comparison under the current setting (Model._add_options, one member).
  _update() {
    const T = this.y.length;
    this._ensureCapacity(T, true);
    this._setColumn(T - 1, this.first[T - 1], this.second[T - 1]);
    // Only BMA weights read per-update evidence; a single member skips the Hessian.
    this.posterior = this._posterior(this.posterior.a, "fisher");
  }

  // Candidate settings for a refit, in Python's evaluation order (lapse innermost, so each
  // geometry is built once). Extension point: additive and split axes go outside the shapes,
  // and the continuous stage (ARD, learn_mix) replaces this grid with a profile plus L-BFGS.
  *refitCandidates() {
    const start = { lapse: this._lapseNow, linear: LINEAR_SHARE };
    const lapses = this.options.lapse === "fit" ? this.options.lapses : [start.lapse];
    for (const length of this.space.lengths) {
      for (const nugget of NUGGETS) {
        for (const scale of SCALES) {
          for (const lapse of lapses) yield { ...start, length, nugget, scale, lapse };
        }
      }
    }
  }

  // Score every candidate by Laplace evidence, keep the best (Model._refit_options).
  refit() {
    const T = this.y.length;
    const y = Float64Array.from(this.y);
    const clock = () => globalThis.performance?.now() ?? Date.now();
    const timing = { kernel: 0, mode: 0, evidence: 0, posterior: 0 };
    let tick = clock();
    const lap = name => {
      const now = clock();
      timing[name] += now - tick;
      tick = now;
    };
    const data = new CompareData(this.space, this.first, this.second);
    const candidates = [];
    let warm = null;
    let warmScale = 1.0;
    let geometryKey = null;
    let unitKg = null;
    for (const hyper of this.refitCandidates()) {
      const geometry = JSON.stringify([hyper.length, hyper.linear, hyper.nugget]);
      if (geometry !== geometryKey) {
        geometryKey = geometry;
        unitKg = data.unitDifferences(GpSpace.weights(hyper));
      }
      const scale2 = hyper.scale ** 2;
      const Kg = unitKg.map(value => scale2 * value);
      let start = null;
      if (warm) {
        const factor = (warmScale / hyper.scale) ** 2;
        start = warm.map(value => value * factor);
      }
      lap("kernel");
      const fit = fitMode(Kg, y, start, hyper.lapse, true);
      lap("mode");
      let { evidence, fellBack } = evidenceAtMode(Kg, fit, this.evidence);
      lap("evidence");
      if (fellBack) {
        // Fisher evidence is biased toward high lapse and scale; rank it last.
        this.evidenceFallbacks += 1;
        evidence -= FALLBACK_PENALTY;
      }
      warm = fit.a;
      warmScale = hyper.scale;
      candidates.push({ hyper, evidence, fellBack, mode: fit.a });
    }
    // Extension point (BMA): keep up to bma_max distinct geometries with softmax weight above
    // bma_min and publish a mixture posterior. argmax keeps the first best (Python's stable sort).
    let best = candidates[0];
    for (const candidate of candidates) if (candidate.evidence > best.evidence) best = candidate;
    this._lapseNow = best.hyper.lapse;
    this._setHyper(best.hyper);
    tick = clock();
    this._rebuild(best.mode);
    lap("posterior");
    this.lastRefit = {
      T, chosen: best.hyper, timing,
      candidates: candidates.map(({ hyper, evidence, fellBack }) => ({ hyper, evidence, fellBack })),
    };
  }

  // KA for every comparison under the current setting, then the posterior at `warm`
  // (Model._set_members).
  _rebuild(warm) {
    const T = this.y.length;
    this._capacity = 0;
    this._ensureCapacity(T, false);
    const cache = new Map();
    for (let t = 0; t < T; t++) this._setColumn(t, this.first[t], this.second[t], cache);
    this.posterior = this._posterior(warm, this.evidence);
    if (this.posterior.fellBack) this.evidenceFallbacks += 1;
  }

  // Rebuild the state for a list of comparisons quickly: replay the refit at the last refit
  // point, then fit the posterior once at the end. The hyperparameters equal a one-by-one replay;
  // the posterior agrees to the mode solver's tolerance. evidenceFallbacks counts only what ran.
  restore(comparisons) {
    if (this.y.length) throw new Error("restore needs a model with no comparisons yet");
    const total = comparisons.length;
    let last = 0;
    for (const at of REFIT_AT) if (at <= total && at > last) last = at;
    for (const [i, [first, second, choseFirst]] of comparisons.entries()) {
      if (first === second) throw new Error("a comparison needs two different voices");
      this.first.push(first);
      this.second.push(second);
      this.y.push(choseFirst ? 1.0 : -1.0);
      if (i + 1 === last) this.refit();
    }
    if (total === last) return this;
    const warm = this.posterior.a;
    this._capacity = 0;
    this._ensureCapacity(total, false);
    const cache = new Map();
    for (let t = 0; t < total; t++) this._setColumn(t, this.first[t], this.second[t], cache);
    this.posterior = this._posterior(warm, "fisher");
    return this;
  }
}

// ---- seeded random numbers --------------------------------------------------------------------

// Seeded generator for draws: a string or number seed, uniform() in [0, 1) and normal().
export function makeRng(seed) {
  let h = 2166136261;
  for (const character of String(seed)) h = Math.imul(h ^ character.charCodeAt(0), 16777619);
  let state = h >>> 0;
  const next = () => {  // mulberry32
    state = (state + 0x6D2B79F5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  return {
    uniform: () => (next() + next() / 4294967296),
    normal() {
      if (spare !== null) {
        const value = spare;
        spare = null;
        return value;
      }
      let u;
      let v;
      let s;
      do {
        u = 2 * this.uniform() - 1;
        v = 2 * this.uniform() - 1;
        s = u * u + v * v;
      } while (s >= 1 || s === 0);
      const factor = Math.sqrt(-2 * Math.log(s) / s);
      spare = v * factor;
      return u * factor;
    },
  };
}
