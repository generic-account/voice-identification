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
// - Refit evidence: "ep" at fixed lapse, or Laplace evidence ("fisher" or "hessian"). EP failure
//   falls back to the observed Hessian, then to penalized Fisher evidence if it is not PD.
// - Refits at REFIT_AT over the discrete grid (shapes × scales, and LAPSES when lapse = "fit"),
//   choosing by argmax (Model._refit_options, discrete path). The pc10+raw learned mix
//   profiles one grid axis at a time, optimizes the shares and scale, then rescores with EP.
//
// Not ported yet: the pilot's legacy path (Model(kernels, "gp") with no options), BMA, ARD,
// additive kernels and other input layouts. Each has a marked extension point below.
//
// Cost: an update is O(n·T + T³), and a refit is O(m² + n·T + candidates · T³), where m is the
// number of compared voices. No n × n matrix is ever stored. Kernel entries are computed from
// the n × d inputs when needed, and pair variances use a lazily built n × T factor, as in Python.

import { standardize } from "./standardize.mjs";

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
  return (1 / Math.sqrt(Math.PI)) / x;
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

// φ(x)/Φ(x), with cancellation of the two Gaussian exponents in the left tail.
export function inverseMills(x) {
  if (x < -1) return Math.sqrt(2 / Math.PI) / erfcxPositive(-x * SQRT1_2);
  return Math.exp(-0.5 * x * x - LOG_SQRT_2PI - logNdtr(x));
}

// ---- dense linear algebra on row-major Float64Array ------------------------------------------

export class LinAlgError extends Error {}

// Lower Cholesky factor of a symmetric matrix (lower triangle read). Throws when not PD,
// with the same test as LAPACK dpotrf (a pivot that is not positive, or NaN).
export function cholesky(A, n, L = new Float64Array(n * n)) {
  for (let i = 0; i < n; i++) {
    const ri = i * n;
    for (let j = 0; j <= i; j++) {
      const rj = j * n;
      const d = A[ri + j] - rowDot(L, ri, rj, j);
      if (i === j) {
        if (!(d > 0)) throw new LinAlgError(`matrix is not positive definite (pivot ${i})`);
        L[ri + i] = Math.sqrt(d);
      } else {
        L[ri + j] = d / L[rj + j];
      }
    }
  }
  return L;
}

// Independent accumulators avoid a dependency chain in the inner product.
export function rowDot(A, a, b, length) {
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  let s3 = 0;
  let k = 0;
  for (; k + 3 < length; k += 4) {
    s0 += A[a + k] * A[b + k];
    s1 += A[a + k + 1] * A[b + k + 1];
    s2 += A[a + k + 2] * A[b + k + 2];
    s3 += A[a + k + 3] * A[b + k + 3];
  }
  for (; k < length; k++) s0 += A[a + k] * A[b + k];
  return (s0 + s1) + (s2 + s3);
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
function whitened(Kg, T, root, M = new Float64Array(T * T)) {
  for (let i = 0; i < T; i++) {
    for (let j = 0; j <= i; j++) M[i * T + j] = root[i] * Kg[i * T + j] * root[j];
    M[i * T + i] += 1;
  }
  return M;
}

// ---- likelihood -------------------------------------------------------------------------------

// log p, its gradient in g, and Fisher information, for choices y = ±1 (likelihood_terms).
export function likelihoodTerms(g, y, lapse, gradient = new Float64Array(g.length),
  fisher = new Float64Array(g.length)) {
  const T = g.length;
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
    return [logp, logq, inverseMills(g), inverseMills(-g)];
  }
  const p = lapse / 2 + (1 - lapse) * ndtr(g);
  const q = lapse === MODEL_LAPSE ? 1 - p : lapse / 2 + (1 - lapse) * ndtr(-g);
  const slope = (1 - lapse) * Math.exp(-0.5 * g * g) / SQRT_2PI;
  return [Math.log(p), Math.log(q), slope / p, slope / q];
}

function logLikelihood(g, y, lapse) {
  let logP = 0;
  for (let i = 0; i < g.length; i++) {
    if (lapse === 0) {
      logP += logNdtr(y[i] * g[i]);
    } else {
      const p = lapse === MODEL_LAPSE
        ? lapse / 2 + (1 - lapse) * ndtr(g[i])
        : lapse / 2 + (1 - lapse) * ndtr(y[i] * g[i]);
      logP += Math.log(lapse === MODEL_LAPSE && y[i] < 0 ? 1 - p : p);
    }
  }
  return logP;
}

// ---- Laplace ----------------------------------------------------------------------------------

// Maximize the log posterior in a = Kg⁻¹ g (_fit_mode). fast = the optional models' path:
// cold-start guard, positive curvature floor, convergence on the stationarity residual.
const MODE_TOLERANCE = 1e-8;

function modeWorkspace(T) {
  return {
    scratch: new Float64Array(T), gradient: new Float64Array(T), fisher: new Float64Array(T),
    root: new Float64Array(T), matrix: new Float64Array(T * T), factor: new Float64Array(T * T),
    b: new Float64Array(T), Kb: new Float64Array(T), aNew: new Float64Array(T),
  };
}

export function fitMode(Kg, y, warm, lapse, fast = true, maxIterations = fast ? 80 : 40,
  workspace = modeWorkspace(y.length)) {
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
  const { scratch, gradient, fisher, root, matrix, factor, b, Kb, aNew } = workspace;
  let aTry = new Float64Array(T);
  let gTry = new Float64Array(T);
  const stationarity = () => {
    matVec(Kg, T, gradient, scratch);
    let residual = 0;
    for (let i = 0; i < T; i++) residual = Math.max(residual, Math.abs(scratch[i] - g[i]));
    return residual;
  };
  for (let iteration = 0; iteration < maxIterations && T; iteration++) {
    likelihoodTerms(g, y, lapse, gradient, fisher);
    if (fast && stationarity() < MODE_TOLERANCE) break;
    for (let i = 0; i < T; i++) {
      const curvature = fast ? Math.max(gradient[i] * (g[i] + gradient[i]), 0.05 * fisher[i]) : fisher[i];
      root[i] = Math.sqrt(curvature);
      b[i] = curvature * g[i] + gradient[i];
    }
    const L = cholesky(whitened(Kg, T, root, matrix), T, factor);
    matVec(Kg, T, b, Kb);
    for (let i = 0; i < T; i++) Kb[i] *= root[i];
    forwardSolve(L, T, Kb);
    backSolve(L, T, Kb);
    for (let i = 0; i < T; i++) aNew[i] = b[i] - root[i] * Kb[i];
    let step = 1.0;
    let value;
    for (;;) {  // halve the step until the objective does not fall
      for (let i = 0; i < T; i++) aTry[i] = a[i] + step * (aNew[i] - a[i]);
      matVec(Kg, T, aTry, gTry);
      value = -0.5 * dot(aTry, gTry) + logLikelihood(gTry, y, lapse);
      if (value >= objective - 1e-10 || step < 1e-3) break;
      step /= 2;
    }
    if (fast && value < objective - 1e-10) break;
    let change = 0;
    if (!fast) for (let i = 0; i < T; i++) change = Math.max(change, Math.abs(gTry[i] - g[i]));
    [a, aTry] = [aTry, a];
    [g, gTry] = [gTry, g];
    objective = value;
    if (!fast && change < 1e-6) break;
  }
  const terms = likelihoodTerms(g, y, lapse);
  gradient.set(terms.gradient);
  const residual = stationarity();
  return { a, g, ...terms, converged: residual < MODE_TOLERANCE, residual };
}

export function fisherFactor(Kg, T, fisher) {
  const root = fisher.map(Math.sqrt);
  return { root, L: cholesky(whitened(Kg, T, root), T) };
}

// Half log det(I + Kg H) for a signed curvature H, or a LinAlgError when the whitened mode
// precision is not PD (_ObservedFactor). With S = sqrt|H| and J = sign(H), the positive block
// of J + S Kg S is PD; the Schur complement of the negative block must be negative definite.
function observedFactor(Kg, T, curvature) {
  const root = curvature.map(c => Math.sqrt(Math.abs(c)));
  const negative = [];
  const positive = [];
  for (let i = 0; i < T; i++) (curvature[i] < 0 ? negative : positive).push(i);
  const signed = (i, j) => root[i] * Kg[i * T + j] * root[j];
  if (!negative.length) {
    const L = cholesky(whitened(Kg, T, root), T);
    return { root, positive, negative, L, halfLogdet: sumLogDiagonal(L, T) };
  }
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
  return { root, positive, negative, L, cross, C,
    halfLogdet: sumLogDiagonal(L, p) + sumLogDiagonal(C, q) };
}

export function observedHalfLogdet(Kg, T, curvature) {
  return observedFactor(Kg, T, curvature).halfLogdet;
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

// ---- EP refit evidence (bench/ep.py) ------------------------------------------------------------

// A square root on the prior's support. For repeated comparisons and cycles, pivoted
// Cholesky drops null directions without jitter. The kernel's positive voice nugget
// separates nonzero comparison directions from the roundoff-sized null directions.
export function epBasis(Kg, T) {
  let norm = 0;
  for (let i = 0; i < T; i++) {
    let row = 0;
    for (let j = 0; j < T; j++) row += Math.abs(Kg[i * T + j]);
    norm = Math.max(norm, row);
  }
  const tolerance = T * EPSILON * norm;
  try {
    const rows = cholesky(Kg, T);
    const widths = Int32Array.from({ length: T }, (_, i) => i + 1);
    if (widths.every((_, i) => rows[i * T + i] ** 2 > tolerance)) {
      return { rows, widths, rank: T };
    }
  } catch (error) {
    if (!(error instanceof LinAlgError)) throw error;
  }

  const order = Int32Array.from({ length: T }, (_, i) => i);
  const residual = Float64Array.from(order, i => Kg[i * T + i]);
  const root = new Float64Array(T * T);
  let rank = 0;
  for (; rank < T; rank++) {
    let best = rank;
    for (let j = rank + 1; j < T; j++) {
      if (residual[order[j]] > residual[order[best]]) best = j;
    }
    const pivot = order[best];
    if (!(residual[pivot] > tolerance)) break;
    order[best] = order[rank];
    order[rank] = pivot;
    const diagonal = Math.sqrt(residual[pivot]);
    root[pivot * T + rank] = diagonal;
    for (let j = rank + 1; j < T; j++) {
      const i = order[j];
      const at = i * T;
      const value = (Kg[at + pivot] - rowDot(root, at, pivot * T, rank)) / diagonal;
      root[at + rank] = value;
      residual[i] -= value * value;
    }
  }
  // Check the Schur complement at termination, including off-diagonal entries in
  // case a non-PSD input has zero residual diagonal and nonzero off-diagonals.
  for (let i = rank; i < T; i++) {
    const a = order[i] * T;
    for (let j = rank; j <= i; j++) {
      const b = order[j];
      if (!(Math.abs(Kg[a + b] - rowDot(root, a, b * T, rank)) <= tolerance)) {
        throw new LinAlgError("compared-difference covariance is not positive semidefinite");
      }
    }
  }
  const widths = new Int32Array(T);
  const rows = new Float64Array(T * rank);
  for (let i = 0; i < T; i++) {
    const original = order[i];
    const width = Math.min(i + 1, rank);
    widths[original] = width;
    rows.set(root.subarray(original * T, original * T + width), original * rank);
  }
  return { rows, widths, rank };
}

// Add weight * x xᵀ, touching just the lower triangle. Both EP rank-one operations
// share this loop. For the precision rebuild, trailing basis entries may be zero.
function addOuterLower(A, stride, width, x, start, weight) {
  for (let i = 0; i < width; i++) {
    const row = i * stride;
    const v = weight * x[start + i];
    let j = 0;
    for (; j + 3 <= i; j += 4) {
      A[row + j] += v * x[start + j];
      A[row + j + 1] += v * x[start + j + 1];
      A[row + j + 2] += v * x[start + j + 2];
      A[row + j + 3] += v * x[start + j + 3];
    }
    for (; j <= i; j++) A[row + j] += v * x[start + j];
  }
}

function epWorkspace(T, rank) {
  return {
    precision: new Float64Array(T), linear: new Float64Array(T), mean: new Float64Array(T),
    covariance: new Float64Array(T * T), column: new Float64Array(T),
    matrix: new Float64Array(rank * rank), factor: new Float64Array(rank * rank),
    natural: new Float64Array(rank), whiteMean: new Float64Array(rank),
    projected: new Float64Array(T * rank),
  };
}

function gpClock() {
  return globalThis.performance?.now() ?? Date.now();
}

export function fitEp(basis, y, lapse, { scale = 1, maxSweeps = 80, timing, workspace } = {}) {
  if (!Number.isInteger(maxSweeps) || maxSweeps < 1) throw new RangeError("maxSweeps must be positive");
  const T = y.length;
  const { rows, widths, rank } = basis;
  if (!rank) return { evidence: -T * LOG2, converged: true, sweeps: 0 };
  const { precision, linear, mean, covariance, column, matrix, factor, natural, whiteMean, projected }
    = workspace ?? epWorkspace(T, rank);
  precision.fill(0);
  linear.fill(0);
  mean.fill(0);
  const scale2 = scale * scale;
  for (let i = 0; i < T; i++) {
    for (let j = 0; j <= i; j++) {
      covariance[i * T + j] = scale2 * rowDot(rows, i * rank, j * rank, Math.min(widths[i], widths[j]));
    }
  }
  let converged = false;
  let sweeps = 0;
  let skipped = 0;
  let naturalDot = 0;
  for (; sweeps < maxSweeps;) {
    sweeps += 1;
    let tick = timing && gpClock();
    let maxChange = 0;
    for (let i = 0; i < T; i++) {
      const row = i * T;
      const marginal = covariance[row + i];
      if (marginal === 0) continue;
      const fraction = 1 - precision[i] * marginal;
      if (!(marginal > 0 && fraction > 0)) throw new LinAlgError("invalid EP cavity variance");
      const variance = marginal / fraction;
      const cavity = (mean[i] - marginal * linear[i]) / fraction;
      const spread = Math.sqrt(1 + variance);
      const z = y[i] * cavity / spread;
      const ratio = lapse === 0 ? inverseMills(z)
        : (1 - lapse) * Math.exp(-0.5 * z * z - LOG_SQRT_2PI) / (lapse / 2 + (1 - lapse) * ndtr(z));
      const curvature = ratio * (z + ratio) / (1 + variance);
      if (curvature < 0) {
        skipped += 1;
        continue;
      }
      const varianceRatio = 1 - variance * curvature;
      const dp = 0.7 * (curvature / varianceRatio - precision[i]);
      const dl = 0.7 * ((y[i] * ratio / spread + curvature * cavity) / varianceRatio - linear[i]);
      maxChange = Math.max(maxChange, Math.abs(dp), Math.abs(dl));
      const denom = 1 + dp * marginal;
      if (!(denom > 0)) throw new LinAlgError("invalid EP site update");
      const meanWeight = (dl - dp * mean[i]) / denom;
      for (let j = 0; j <= i; j++) column[j] = covariance[row + j];
      for (let j = i + 1; j < T; j++) column[j] = covariance[j * T + i];
      for (let j = 0; j < T; j++) mean[j] += column[j] * meanWeight;
      if (dp !== 0) addOuterLower(covariance, T, T, column, 0, -dp / denom);
      precision[i] += dp;
      linear[i] += dl;
    }
    if (timing) {
      const now = gpClock();
      timing.epSites += now - tick;
      tick = now;
    }

    converged = maxChange < 1e-7;
    // The sequential updates already represent the current Gaussian. Refresh from
    // the sites every eight sweeps and at exit to bound accumulated roundoff.
    if (!converged && sweeps < maxSweeps && sweeps % 8 !== 0) continue;
    matrix.fill(0);
    natural.fill(0);
    for (let i = 0; i < rank; i++) matrix[i * rank + i] = 1;
    for (let i = 0; i < T; i++) {
      if (precision[i] !== 0) addOuterLower(matrix, rank, widths[i], rows, i * rank, precision[i] * scale2);
      for (let j = 0; j < widths[i]; j++) natural[j] += scale * linear[i] * rows[i * rank + j];
    }
    cholesky(matrix, rank, factor);
    whiteMean.set(natural);
    forwardSolve(factor, rank, whiteMean);
    naturalDot = dot(whiteMean, whiteMean);
    backSolve(factor, rank, whiteMean);
    for (let i = 0; i < T; i++) {
      const at = i * rank;
      const row = projected.subarray(at, at + rank);
      row.set(rows.subarray(at, at + rank));
      forwardSolve(factor, rank, row);
      mean[i] = scale * dot(rows.subarray(at, at + widths[i]), whiteMean, widths[i]);
    }
    for (let i = 0; i < T; i++) {
      for (let j = 0; j <= i; j++) covariance[i * T + j] = scale2 * rowDot(projected, i * rank, j * rank, rank);
    }
    if (timing) timing.epRebuild += gpClock() - tick;
    if (converged) break;
  }
  let correction = 0;
  for (let i = 0; i < T; i++) {
    const marginal = covariance[i * T + i];
    const fraction = 1 - precision[i] * marginal;
    if (!(fraction > 0)) throw new LinAlgError("invalid final EP cavity variance");
    const variance = marginal / fraction;
    const cavity = (mean[i] - marginal * linear[i]) / fraction;
    const z = y[i] * cavity / Math.sqrt(1 + variance);
    const tilted = lapse === 0 ? logNdtr(z) : Math.log(lapse / 2 + (1 - lapse) * ndtr(z));
    const denom = 1 + precision[i] * variance;
    const site = -0.5 * Math.log(denom)
      + (variance * linear[i] ** 2 + 2 * cavity * linear[i] - precision[i] * cavity ** 2) / (2 * denom);
    correction += tilted - site;
  }
  const evidence = 0.5 * naturalDot - sumLogDiagonal(factor, rank) + correction;
  return { evidence, converged: converged && Number.isFinite(evidence), sweeps, skipped };
}

// Match Model._refit_score: a failed EP evaluation counts once, even if its Hessian
// also fails. Only a Fisher fallback receives the ranking penalty.
export function refitScore(Kg, fit, method, ep = null) {
  if (method === "ep" && ep?.converged) {
    return { evidence: ep.evidence, fellBack: false, method: "ep" };
  }
  const laplaceMethod = method === "ep" ? "hessian" : method;
  const score = evidenceAtMode(Kg, fit, laplaceMethod);
  return {
    evidence: score.evidence - (score.fellBack ? FALLBACK_PENALTY : 0),
    fellBack: method === "ep" || score.fellBack,
    method: score.fellBack ? "fisher" : laplaceMethod,
  };
}

export function retryMode(Kg, y, initial, lapse, workspace) {
  const continued = fitMode(Kg, y, initial.a, lapse, true, 160, workspace);
  if (continued.converged) return continued;
  const cold = fitMode(Kg, y, null, lapse, true, 160, workspace);
  const objective = fit => fit.logP - 0.5 * dot(fit.a, fit.g);
  if (objective(cold) > objective(continued) + 1e-10) return cold;
  if (cold.converged && objective(cold) >= objective(continued) - 1e-10) return cold;
  return continued;
}

// ---- inputs and kernels -----------------------------------------------------------------------

// Absolute loudness labels excluded by bench/model.py Kernels.
const LEVEL_LABELS = new Set([
  "Loudness, mean", "Loudness, 20th percentile", "Loudness, median",
  "Loudness, 80th percentile", "Loudness, 20–80 range", "Loudness, rising slope",
  "Loudness, rising slope variation", "Loudness, falling slope",
  "Loudness, falling slope variation", "Equivalent sound level (dB)",
]);

function rawBlock(raw, rawNames, n) {
  const d = raw.length / n;
  if (!(raw instanceof Float64Array) || !Number.isInteger(d) || d < 1 || !raw.every(Number.isFinite)) {
    throw new Error("raw must contain one row per voice and at least one measurement");
  }
  if (rawNames != null && rawNames.length !== d) {
    throw new Error("rawNames must contain one label per raw measurement");
  }
  const keep = Array.from({ length: d }, (_, k) => k)
    .filter(k => !LEVEL_LABELS.has(rawNames?.[k]));
  if (!keep.length) throw new Error("raw must contain a measurement independent of absolute loudness");
  const values = new Float64Array(n * keep.length);
  for (let i = 0; i < n; i++) keep.forEach((k, j) => { values[i * keep.length + j] = raw[i * d + k]; });
  return new GpSpace(standardize(values, n, keep.length), n, keep.length);
}

// Each block has its own centered inputs, median distance and linear normalization.
export class GpSpace {
  constructor(pcs, n = pcs.length, d = undefined, { raw, rawNames } = {}) {
    // pcs: array of rows, or a row-major Float64Array with n and d given.
    if (!(pcs instanceof Float64Array)) {
      if (!Array.isArray(pcs) || !pcs.length || n !== pcs.length) throw new TypeError("invalid PCA rows");
      d = pcs[0]?.length;
      const flat = new Float64Array(n * d);
      for (const [i, row] of pcs.entries()) {
        if (row?.length !== d || !Array.from(row).every(Number.isFinite)) throw new TypeError("invalid PCA row");
        flat.set(row, i * d);
      }
      pcs = flat;
    }
    if (!Number.isSafeInteger(n) || !Number.isSafeInteger(d) || n < 2 || d < 1 || pcs.length !== n * d) {
      throw new Error("need at least two voices and one PCA axis");
    }
    if (!pcs.every(Number.isFinite)) throw new TypeError("invalid PCA values");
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
    this.rawBlock = raw == null ? null : rawBlock(raw, rawNames, n);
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
    return this.trace === 0 ? 0 : this.innerProduct(i, j) / this.trace * this.n;  // average diagonal 1
  }

  // Unit-scale kernel weights for a gp setting (Model._unit, one block, no additive part).
  static weights(hyper) {
    const wNugget = hyper.nugget;
    const wLinear = hyper.linear ?? LINEAR_SHARE;
    const weights = { wMatern: 1 - wNugget - wLinear - 0.0, wLinear, wNugget,
      length: hyper.length, scale2: hyper.scale ** 2 };
    if (hyper.split !== undefined) weights.split = hyper.split;
    return weights;
  }

  unitFrom(distance, linear, same, w, lengthDistance, rawDistance, rawLinear, rawLengthDistance) {
    let matern = matern52(distance, lengthDistance);
    if (w.split !== undefined) {
      matern = w.split * matern + (1 - w.split) * matern52(rawDistance, rawLengthDistance);
      linear = w.split * linear + (1 - w.split) * rawLinear;
    }
    const value = w.wMatern * matern + w.wLinear * linear;
    return same ? value + w.wNugget : value;
  }

  unitEntry(i, j, w) {
    if (w.split !== undefined) {
      const raw = this.rawBlock;
      return this.unitFrom(this.distance(i, j), this.linear(i, j), i === j, w,
        w.length * this.medianDistance, raw.distance(i, j), raw.linear(i, j), w.length * raw.medianDistance);
    }
    return this.unitFrom(this.distance(i, j), this.linear(i, j), i === j, w, w.length * this.medianDistance);
  }

  // Prior covariance column K[:, j] for the setting `w`.
  kernelColumn(j, w, out = new Float64Array(this.n)) {
    if (w.split !== undefined) {
      for (let i = 0; i < this.n; i++) out[i] = this.kernelEntry(i, j, w);
      return out;
    }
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

function matern52(distance, lengthDistance) {
  const r = SQRT5 * distance / lengthDistance;
  return (1 + r + r * r / 3) * Math.exp(-r);
}

// ---- comparisons in compared-voice space (_Data) -------------------------------------------------

class CompareData {
  constructor(space, first, second, mixed) {
    const index = [...new Set([...first, ...second])].sort((p, q) => p - q);
    const position = new Map(index.map((voice, i) => [voice, i]));
    this.index = index;
    this.pf = first.map(v => position.get(v));
    this.ps = second.map(v => position.get(v));
    const m = index.length;
    // Distances and linear kernel among the compared voices, shared by every grid setting.
    this.distance = new Float64Array(m * m);
    this.linear = new Float64Array(m * m);
    const raw = mixed ? space.rawBlock : null;
    this.rawDistance = raw && new Float64Array(m * m);
    this.rawLinear = raw && new Float64Array(m * m);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < m; j++) {
        if (raw) {
          this.rawDistance[i * m + j] = raw.distance(index[i], index[j]);
          this.rawLinear[i * m + j] = raw.linear(index[i], index[j]);
        }
        this.distance[i * m + j] = space.distance(index[i], index[j]);
        this.linear[i * m + j] = space.linear(index[i], index[j]);
      }
    }
    this.space = space;
  }

  // P U Pᵀ for the unit kernel U on the compared voices: covariance of compared differences.
  unitDifferences(w) {
    const m = this.index.length;
    const lengthDistance = w.length * this.space.medianDistance;
    const rawLengthDistance = w.length * (this.space.rawBlock?.medianDistance ?? 1);
    const U = new Float64Array(m * m);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < m; j++) {
        const at = i * m + j;
        U[at] = this.space.unitFrom(this.distance[at], this.linear[at], i === j, w, lengthDistance,
          this.rawDistance?.[at], this.rawLinear?.[at], rawLengthDistance);
      }
    }
    return this.sandwich(U);
  }

  sandwich(U) {
    const m = this.index.length;
    const T = this.pf.length;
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

// The signed Cholesky factors give R = (I + H Kg)⁻¹ H as a difference of Gram matrices.
function precisionUpdate({ root, positive, negative, L, cross, C }) {
  const T = root.length;
  const p = positive.length;
  const q = negative.length;
  const columns = new Float64Array(T * T);
  for (let j = 0; j < p; j++) {
    const at = positive[j] * T;
    columns[at + j] = root[positive[j]];
    const forward = forwardSolve(L, p, columns.subarray(at, at + p));
    for (let k = 0; k < q; k++) columns[at + p + k] = -dot(cross[k], forward);
  }
  for (let k = 0; k < q; k++) columns[negative[k] * T + p + k] = root[negative[k]];
  const R = new Float64Array(T * T);
  for (let i = 0; i < T; i++) {
    if (q) forwardSolve(C, q, columns.subarray(i * T + p, (i + 1) * T));
    for (let j = 0; j <= i; j++) {
      const value = rowDot(columns, i * T, j * T, p)
        - rowDot(columns, i * T + p, j * T + p, q);
      R[i * T + j] = R[j * T + i] = value;
    }
  }
  return R;
}

// Pivoted elimination for the mode response when observed precision is indefinite.
function solveModeResponse(Kg, curvature, rhs) {
  const n = rhs.length;
  const A = Kg.map((value, at) => {
    const i = Math.floor(at / n);
    return curvature[i] * value + (at % n === i ? 1 : 0);
  });
  const b = rhs.slice();
  for (let i = 0; i < n; i++) {
    let pivot = i;
    for (let j = i + 1; j < n; j++) {
      if (Math.abs(A[j * n + i]) > Math.abs(A[pivot * n + i])) pivot = j;
    }
    if (Math.abs(A[pivot * n + i]) <= EPSILON) return leastSquares(Kg, curvature, rhs);
    if (pivot !== i) {
      for (let k = i; k < n; k++) {
        const a = i * n + k;
        const c = pivot * n + k;
        [A[a], A[c]] = [A[c], A[a]];
      }
      [b[i], b[pivot]] = [b[pivot], b[i]];
    }
    for (let j = i + 1; j < n; j++) {
      const factor = A[j * n + i] / A[i * n + i];
      for (let k = i + 1; k < n; k++) A[j * n + k] -= factor * A[i * n + k];
      b[j] -= factor * b[i];
    }
  }
  return backSolveUpper(A, n, b);
}

function backSolveUpper(A, n, b) {
  for (let i = n - 1; i >= 0; i--) {
    let value = b[i];
    for (let j = i + 1; j < n; j++) value -= A[i * n + j] * b[j];
    b[i] = value / A[i * n + i];
  }
  return b;
}

// Minimum-norm response at singular precision, using a one-sided Jacobi SVD.
// Store columns contiguously for the orthogonalization sweeps.
function leastSquares(Kg, curvature, rhs) {
  const n = rhs.length;
  const A = new Float64Array(n * n);
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    V[i * n + i] = 1;
    for (let j = 0; j < n; j++) A[i * n + j] = curvature[j] * Kg[j * n + i] + (i === j ? 1 : 0);
  }
  for (let sweep = 0; sweep < 30; sweep++) {
    let changed = false;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const a = i * n;
        const b = j * n;
        const aa = rowDot(A, a, a, n);
        const bb = rowDot(A, b, b, n);
        const ab = rowDot(A, a, b, n);
        if (Math.abs(ab) <= EPSILON * Math.sqrt(aa * bb)) continue;
        const tau = (bb - aa) / (2 * ab);
        const t = (tau < 0 ? -1 : 1) / (Math.abs(tau) + Math.hypot(1, tau));
        const c = 1 / Math.hypot(1, t);
        for (const matrix of [A, V]) {
          for (let k = 0; k < n; k++) {
            const x = matrix[a + k];
            const y = matrix[b + k];
            matrix[a + k] = c * (x - t * y);
            matrix[b + k] = c * (y + t * x);
          }
        }
        changed = true;
      }
    }
    if (!changed) break;
  }
  const norm2 = rhs.map((_, i) => rowDot(A, i * n, i * n, n));
  const cutoff = EPSILON * norm2.reduce((max, value) => Math.max(max, value), 0);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (norm2[i] <= cutoff) continue;
    const weight = dot(A.subarray(i * n, (i + 1) * n), rhs) / norm2[i];
    for (let j = 0; j < n; j++) out[j] += V[i * n + j] * weight;
  }
  return out;
}

function lbfgsBox(objective, x, lower, upper, iterations, start) {
  let [f, g] = start;
  const clip = (value, i) => Math.max(lower[i], Math.min(upper[i], value));
  const history = [];
  for (let iteration = 0; iteration < iterations; iteration++) {
    if (Math.max(...x.map((v, i) => Math.abs(v - clip(v - g[i], i)))) < 1e-3) break;
    const q = g.slice();
    const alpha = [];
    for (let k = history.length - 1; k >= 0; k--) {
      const { s, y, rho } = history[k];
      alpha[k] = rho * dot(s, q);
      for (let i = 0; i < q.length; i++) q[i] -= alpha[k] * y[i];
    }
    if (history.length) {
      const { s, y } = history.at(-1);
      const factor = dot(s, y) / dot(y, y);
      for (let i = 0; i < q.length; i++) q[i] *= factor;
    }
    for (const [k, { s, y, rho }] of history.entries()) {
      const factor = alpha[k] - rho * dot(y, q);
      for (let i = 0; i < q.length; i++) q[i] += s[i] * factor;
    }
    const direction = value => value.map((v, i) =>
      (x[i] <= lower[i] && v > 0) || (x[i] >= upper[i] && v < 0) ? 0 : -v);
    let d = direction(q);
    if (dot(g, d) >= 0) {
      history.length = 0;
      d = direction(g);
    }
    const biggest = Math.max(...d.map(Math.abs));
    if (biggest > 1.5) d = d.map(v => v * (1.5 / biggest));
    let next, fNew, gNew, s;
    let accepted = false;
    for (let step = 1, k = 0; k < 10; k++, step /= 2) {
      next = x.map((v, i) => clip(v + step * d[i], i));
      [fNew, gNew] = objective(next);
      s = next.map((v, i) => v - x[i]);
      if (fNew <= f + 1e-4 * dot(g, s)) {
        accepted = true;
        break;
      }
    }
    if (!accepted) break;
    const y = gNew.map((v, i) => v - g[i]);
    const sy = dot(s, y);
    if (sy > 1e-10) {
      history.push({ s, y, rho: 1 / sy });
      if (history.length > 6) history.shift();
    }
    const improvement = f - fNew;
    [x, f, g] = [next, fNew, gNew];
    if (improvement < 1e-4) break;
  }
  return x;
}

function mixTheta({ scale, linear, nugget, split }) {
  return [Math.log(scale), Math.log(1 - linear - nugget), Math.log(linear),
    Math.log(nugget), Math.log(split / (1 - split))];
}

function mixHyper(theta, base) {
  const max = Math.max(theta[1], theta[2], theta[3]);
  const shares = theta.slice(1, 4).map(v => Math.exp(v - max));
  const total = shares[0] + shares[1] + shares[2];
  return { ...base, scale: Math.exp(theta[0]), linear: shares[1] / total,
    nugget: shares[2] / total, split: 1 / (1 + Math.exp(-theta[4])) };
}

function fitMix(data, y, base, warm, previous, options, workspace) {
  const center = mixTheta(base);
  const sd = [options.scalePriorSd, ...Array(4).fill(options.mixPriorSd)];
  const lower = center.map((v, i) => i ? v - 4 : Math.log(SCALES[0]));
  const upper = center.map((v, i) => i ? v + 4 : Math.log(SCALES.at(-1)));
  const T = y.length;
  const m = data.index.length;
  const lengthPc = base.length * data.space.medianDistance;
  const lengthRaw = base.length * data.space.rawBlock.medianDistance;
  const pcMatern = data.distance.map(v => matern52(v, lengthPc));
  const rawMatern = data.rawDistance.map(v => matern52(v, lengthRaw));
  const logPrior = theta => -0.5 * theta.reduce((sum, v, i) => sum + ((v - center[i]) / sd[i]) ** 2, 0);
  let fallbacks = 0;

  function objective(theta) {
    const hyper = mixHyper(theta, base);
    const { wMatern, wLinear, wNugget, scale2, split } = GpSpace.weights(hyper);
    const matern = pcMatern.map((v, i) => split * v + (1 - split) * rawMatern[i]);
    const linear = data.linear.map((v, i) => split * v + (1 - split) * data.rawLinear[i]);
    const U = matern.map((v, i) => wMatern * v + wLinear * linear[i] + (i % (m + 1) === 0 ? wNugget : 0));
    const Kg = data.sandwich(U).map(v => scale2 * v);
    const fit = fitMode(Kg, y, warm, base.lapse, true, 80, workspace);
    warm = fit.a;
    const { a, g } = fit;
    const curvature = fit.gradient.map((v, i) => v * (g[i] + v));
    const slope = new Float64Array(T);
    const logFisherSlope = new Float64Array(T);
    for (let i = 0; i < T; i++) {
      const [, , p, q] = choiceTerms(g[i], base.lapse);
      const gradient = y[i] > 0 ? p : -q;
      const observed = gradient * (g[i] + gradient);
      slope[i] = gradient - observed * (g[i] + 2 * gradient);
      logFisherSlope[i] = -2 * g[i] - p + q;
    }
    let observed;
    try {
      observed = observedFactor(Kg, T, curvature);
    } catch (error) {
      if (!(error instanceof LinAlgError)) throw error;
      fallbacks++;
    }
    let R, u, halfLogdet;
    if (observed) {
      R = precisionUpdate(observed);
      halfLogdet = observed.halfLogdet;
      const s2 = new Float64Array(T);
      const column = new Float64Array(T);
      for (let i = 0; i < T; i++) {
        column.set(Kg.subarray(i * T, (i + 1) * T));
        const variance = Kg[i * T + i] - dot(column, matVec(R, T, column));
        s2[i] = -0.5 * variance * slope[i];
      }
      const correction = matVec(R, T, matVec(Kg, T, s2));
      u = s2.map((v, i) => v - correction[i]);
    } else {
      const { root, L } = fisherFactor(Kg, T, fit.fisher);
      halfLogdet = sumLogDiagonal(L, T);
      const s2 = new Float64Array(T);
      R = new Float64Array(T * T);
      for (let i = 0; i < T; i++) {
        const column = new Float64Array(T);
        column[i] = 1;
        backSolve(L, T, forwardSolve(L, T, column));
        s2[i] = -0.5 * (1 - column[i]) * logFisherSlope[i];
        for (let j = 0; j < T; j++) R[i * T + j] = root[i] * column[j] * root[j];
      }
      u = solveModeResponse(Kg, curvature, s2);
    }

    const alpha = new Float64Array(m);
    const beta = new Float64Array(m);
    const left = new Float64Array(m * T);
    for (let i = 0; i < T; i++) {
      const f = data.pf[i];
      const s = data.ps[i];
      alpha[f] += a[i];
      alpha[s] -= a[i];
      beta[f] += u[i];
      beta[s] -= u[i];
      for (let j = 0; j < T; j++) {
        left[f * T + j] += R[i * T + j];
        left[s * T + j] -= R[i * T + j];
      }
    }
    const back = new Float64Array(m * m);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < T; j++) {
        back[i * m + data.pf[j]] += left[i * T + j];
        back[i * m + data.ps[j]] -= left[i * T + j];
      }
    }
    let onUnit = 0, onMatern = 0, onLinear = 0, onNugget = 0, onSplit = 0;
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < m; j++) {
        const k = i * m + j;
        const G = 0.5 * (alpha[i] * alpha[j] - back[k])
          + 0.5 * (alpha[i] * beta[j] + beta[i] * alpha[j]);
        onUnit += G * U[k];
        onMatern += G * matern[k];
        onLinear += G * linear[k];
        if (i === j) onNugget += G;
        onSplit += G * (wMatern * (pcMatern[k] - rawMatern[k])
          + wLinear * (data.linear[k] - data.rawLinear[k]));
      }
    }
    const gradient = [2 * scale2 * onUnit, scale2 * wMatern * (onMatern - onUnit),
      scale2 * wLinear * (onLinear - onUnit), scale2 * wNugget * (onNugget - onUnit),
      scale2 * split * (1 - split) * onSplit];
    const evidence = -0.5 * dot(a, g) + fit.logP - halfLogdet;
    return [-(evidence + logPrior(theta)), gradient.map((v, i) => -v + (theta[i] - center[i]) / sd[i] ** 2)];
  }

  let x = center;
  let start = objective(center);
  if (previous) {
    const point = mixTheta(previous).map((v, i) => Math.max(lower[i], Math.min(upper[i], v)));
    const trial = objective(point);
    if (trial[0] < start[0]) [x, start] = [point, trial];
  }
  const optimum = lbfgsBox(objective, x, lower, upper, options.fitIterations, start);
  return { optimum: mixHyper(optimum, base), center: mixHyper(center, base),
    logPrior: logPrior(optimum), fallbacks };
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
      this.converged = true;
      this.residual = 0;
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
    this.converged = fit.converged;
    this.residual = fit.residual;
    this.gradient = fit.gradient;
    this.mean = new Float64Array(n);
    for (let v = 0; v < n; v++) {
      const row = v * stride;
      let s = 0;
      for (let t = 0; t < T; t++) s += KA[row + t] * fit.gradient[t];
      this.mean[v] = s;
    }
  }

  // V[v] = L⁻¹ (root ⊙ KA[v]), voice-major n × T, built on first use: O(n·T²). Four voices
  // are solved together (each L entry is loaded once for four independent sums); every
  // voice's arithmetic is the same as solving it alone.
  get V() {
    if (this._V === null) {
      const { T, stride, L, root, KA } = this;
      const n = this.space.n;
      const V = new Float64Array(n * T);
      let v0 = 0;
      for (; v0 + 3 < n; v0 += 4) {
        const r0 = v0 * T;
        const r1 = r0 + T;
        const r2 = r1 + T;
        const r3 = r2 + T;
        for (let t = 0; t < T; t++) {
          const rt = t * T;
          let s0 = root[t] * KA[v0 * stride + t];
          let s1 = root[t] * KA[(v0 + 1) * stride + t];
          let s2 = root[t] * KA[(v0 + 2) * stride + t];
          let s3 = root[t] * KA[(v0 + 3) * stride + t];
          for (let k = 0; k < t; k++) {
            const l = L[rt + k];
            s0 -= l * V[r0 + k];
            s1 -= l * V[r1 + k];
            s2 -= l * V[r2 + k];
            s3 -= l * V[r3 + k];
          }
          const pivot = L[rt + t];
          V[r0 + t] = s0 / pivot;
          V[r1 + t] = s1 / pivot;
          V[r2 + t] = s2 / pivot;
          V[r3 + t] = s3 / pivot;
        }
      }
      for (let v = v0; v < n; v++) {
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
    const unique = [...new Set(index)];
    const m = unique.length;
    const positions = new Map(unique.map((voice, i) => [voice, i]));
    const C = this.covariance(unique);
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
        let s = this.mean[unique[i]];
        for (let k = 0; k <= i; k++) s += L[i * m + k] * z[k];
        f[i] = s;
      }
      out.push(index.length === m ? f : Float64Array.from(index, voice => f[positions.get(voice)]));
    }
    return out;
  }
}

// ---- model ------------------------------------------------------------------------------------

function validLapse(value) {
  return typeof value === "number" && (value === 0 || (MIN_LAPSE <= value && value <= 1));
}

export function validateVoice(index, n) {
  if (!Number.isInteger(index) || index < 0 || index >= n) throw new RangeError("invalid voice index");
}

export function validateComparisons(comparisons, n) {
  if (!Array.isArray(comparisons)) throw new TypeError("comparisons must be an array");
  for (const comparison of comparisons) {
    if (!Array.isArray(comparison) || comparison.length !== 3) {
      throw new TypeError("a comparison must contain two indices and a choice");
    }
    validateComparison(...comparison, n);
  }
}

function validateComparison(first, second, choseFirst, n) {
  validateVoice(first, n);
  validateVoice(second, n);
  if (first === second) throw new Error("a comparison needs two different voices");
  if (typeof choseFirst !== "boolean") throw new TypeError("choice must be a boolean");
}

// Refit the gp kernel by evidence as comparisons arrive (Model with options, discrete path).
//
// options: lapse (number or "fit"), evidence ("ep", "hessian" or "fisher"; default "hessian"),
// lapses (the "fit" grid), average ("argmax" only), refitLag (default 0).
// EP uses a fixed lapse (default 0.04). refit_lag is the benchmark config spelling.
export class GpModel {
  constructor(space, { lapse = MODEL_LAPSE, evidence = "hessian", lapses = LAPSES, average = "argmax",
    ard = false, learn_mix = false, learnMix = learn_mix, additive = false, inputs = "pc10",
    mix_prior_sd = 1, mixPriorSd = mix_prior_sd, scale_prior_sd = 1, scalePriorSd = scale_prior_sd,
    fit_iterations = 12, fitIterations = fit_iterations, retryUnconverged = false, refit_lag = 0, refitLag = refit_lag } = {}) {
    if (average !== "argmax") throw new Error("only average = 'argmax' is ported (BMA: see refit)");
    if (ard || additive || !["pc10", "pc10+raw"].includes(inputs)) {
      throw new Error("ard, additive and inputs other than pc10 or pc10+raw are not ported yet");
    }
    if (inputs === "pc10+raw" && !space.rawBlock) throw new Error("pc10+raw needs the raw measurements");
    if (typeof lapse === "string" ? lapse !== "fit" : !validLapse(lapse)) throw new Error(`invalid lapse ${lapse}`);
    if (!["ep", "hessian", "fisher"].includes(evidence)) throw new Error(`invalid evidence ${evidence}`);
    if (evidence === "ep" && lapse === "fit") throw new Error("EP needs a fixed lapse");
    lapses = [...new Set(lapses)];
    if (!lapses.length || !lapses.every(validLapse)) throw new Error("lapses must supply valid lapses");
    this.space = space;
    if (typeof retryUnconverged !== "boolean") throw new Error("retryUnconverged must be a boolean");
    if (!Number.isSafeInteger(refitLag) || refitLag < 0) throw new Error("refitLag must be a nonnegative integer");
    if (refitLag && (lapse === "fit" || retryUnconverged)) {
      throw new Error("refitLag requires a fixed lapse and the benchmark's refit scoring");
    }
    this.options = { lapse, evidence, lapses, average, retryUnconverged, refitLag };
    if (inputs === "pc10+raw") this.options.inputs = inputs;
    if (learnMix) {
      if (inputs !== "pc10+raw" || evidence !== "ep" || lapse !== MODEL_LAPSE || retryUnconverged) {
        throw new Error("learnMix requires pc10+raw, EP, fixed lapse 0.04 and benchmark scoring");
      }
      if (![mixPriorSd, scalePriorSd].every(sd => Number.isFinite(sd) && sd > 0)) {
        throw new Error("prior standard deviations must be finite and positive");
      }
      if (!Number.isSafeInteger(fitIterations) || fitIterations < 1) {
        throw new Error("fitIterations must be a positive integer (Python rejects fit_iterations < 1)");
      }
      Object.assign(this.options, { learnMix, mixPriorSd, scalePriorSd, fitIterations });
    }
    this._lastSearch = null;
    this.evidence = evidence;
    this.evidenceFallbacks = 0;
    this.first = [];
    this.second = [];
    this.y = [];
    this.lastRefit = null;
    this.refitApplications = [];
    this._pendingRefits = [];
    let lapseNow = lapse === "fit" ? MODEL_LAPSE : lapse;
    if (lapse === "fit" && !lapses.includes(lapseNow)) lapseNow = lapses[0];
    this._lapseNow = lapseNow;
    this._setHyper({ ...DEFAULT_HYPER, ...this._extrasStart() });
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
    validateComparison(first, second, choseFirst, this.space.n);
    this._append(first, second, choseFirst);
  }

  _record(first, second, choseFirst) {
    this.first.push(first);
    this.second.push(second);
    this.y.push(choseFirst ? 1.0 : -1.0);
  }

  // The worker can start a refit search on a snapshot and supply a getter for its
  // result. Only the comparison where this result is due needs to await it.
  _append(first, second, choseFirst, startRefit) {
    this._record(first, second, choseFirst);
    if (REFIT_AT.has(this.T)) {
      let getResult;
      if (startRefit) {
        getResult = startRefit(this._lastSearch);
      } else {
        const selection = this._selectRefit(this._lastSearch?.()?.searchState);
        getResult = () => selection;
      }
      if (this.options.learnMix) this._lastSearch = getResult;
      this._pendingRefits.push({ at: this.T, getResult });
    }
    const pending = this._pendingRefits[0];
    if (pending && this.T - pending.at === this.options.refitLag) {
      const apply = selection => {
        this._applyRefit(selection);
        this._pendingRefits.shift();
      };
      const selection = pending.getResult();
      if (selection instanceof Promise) return selection.then(apply);
      apply(selection);
    } else {
      this._update();
    }
  }

  // One more comparison under the current setting (Model._add_options, one member).
  _update() {
    const T = this.y.length;
    this._ensureCapacity(T, true);
    this._setColumn(T - 1, this.first[T - 1], this.second[T - 1]);
    // Only BMA weights read per-update evidence; a single member skips the Hessian.
    this.posterior = this._posterior(this.posterior.a, "fisher");
  }

  _extrasStart() {
    const start = { lapse: this._lapseNow, linear: LINEAR_SHARE };
    if (this.options.inputs === "pc10+raw") start.split = 0.5;
    return start;
  }

  // Python evaluates lapse innermost, so each kernel geometry is built once.
  *refitCandidates() {
    const start = this._extrasStart();
    const lapses = this.options.lapse === "fit" ? this.options.lapses : [start.lapse];
    for (const length of this.space.lengths) {
      for (const nugget of NUGGETS) {
        for (const scale of SCALES) {
          for (const lapse of lapses) yield { ...start, length, nugget, scale, lapse };
        }
      }
    }
  }

  refit() {
    const selection = this._selectRefit(this._lastSearch?.()?.searchState);
    if (this.options.learnMix) this._lastSearch = () => selection;
    this._applyRefit(selection);
  }

  // Score the refit candidates (Model._refit_options) without changing the serving model.
  // The Laplace warm-start chain determines the fallback scores and the selected mode.
  _selectRefit(searchState) {
    const T = this.y.length;
    const y = Float64Array.from(this.y);
    const timing = { kernel: 0, mode: 0, evidence: 0, posterior: 0, epBasis: 0, epSites: 0, epRebuild: 0 };
    let tick = gpClock();
    const lap = name => {
      const now = gpClock();
      timing[name] += now - tick;
      tick = now;
    };
    const data = new CompareData(this.space, this.first, this.second, this.options.inputs === "pc10+raw");
    const candidates = [];
    const workspace = modeWorkspace(T);
    const Kg = new Float64Array(T * T);
    const start = new Float64Array(T);
    let warm = null;
    let warmScale = 1.0;
    let geometryKey = null;
    let scale2 = 0;
    let unitKg;
    let basis;
    let epBuffers;
    const evaluated = new Map();
    let continuousFallbacks = 0;
    const evaluate = (hyper, logPrior = 0) => {
      const key = JSON.stringify([hyper.length, hyper.linear, hyper.nugget, hyper.split ?? null,
        hyper.scale, hyper.lapse]);
      if (this.options.learnMix && evaluated.has(key)) {
        const candidate = evaluated.get(key);
        candidate.logPrior = logPrior;
        return candidate;
      }
      const geometry = JSON.stringify([hyper.length, hyper.linear, hyper.nugget, hyper.split ?? null]);
      if (geometry !== geometryKey) {
        geometryKey = geometry;
        unitKg = data.unitDifferences(GpSpace.weights(hyper));
        scale2 = 0;
        basis = null;
        if (this.evidence === "ep" && !this.options.learnMix) {
          lap("kernel");
          try {
            basis = epBasis(unitKg, T);
          } catch (error) {
            if (!(error instanceof LinAlgError)) throw error;
          }
          lap("epBasis");
          if (basis && epBuffers?.rank !== basis.rank) {
            epBuffers = { rank: basis.rank, workspace: epWorkspace(T, basis.rank) };
          }
        }
      }
      if (hyper.scale ** 2 !== scale2) {
        scale2 = hyper.scale ** 2;
        for (let i = 0; i < Kg.length; i++) Kg[i] = unitKg[i] * scale2;
      }
      if (warm) {
        const factor = (warmScale / hyper.scale) ** 2;
        for (let i = 0; i < T; i++) start[i] = warm[i] * factor;
      }
      lap("kernel");
      const fit = fitMode(Kg, y, warm ? start : null, hyper.lapse, true, 80, workspace);
      lap("mode");
      let ep = null;
      if (basis || this.options.learnMix) {
        try {
          ep = this.options.learnMix
            ? fitEp(epBasis(Kg, T), y, hyper.lapse, { timing })
            : fitEp(basis, y, hyper.lapse, { scale: hyper.scale, timing, workspace: epBuffers.workspace });
        } catch (error) {
          if (!(error instanceof LinAlgError)) throw error;
        }
      }
      warm = fit.a;
      warmScale = hyper.scale;
      const candidate = { hyper, fit, ep, rank: basis?.rank, retried: false, logPrior,
        ...refitScore(Kg, fit, this.evidence, ep) };
      candidates.push(candidate);
      if (this.options.learnMix) evaluated.set(key, candidate);
      lap("evidence");
      return candidate;
    };

    let mix;
    let finalists = candidates;
    const select = list => list.reduce((best, c) =>
      c.evidence + c.logPrior > best.evidence + best.logPrior ? c : best);
    if (this.options.learnMix) {
      let choice = { ...DEFAULT_HYPER, ...searchState?.seed, ...this._extrasStart() };
      let seedFit;
      for (const [name, values] of [
        ["length", this.space.lengths], ["nugget", NUGGETS], ["split", [0.25, 0.5, 0.75]], ["scale", SCALES],
      ]) {
        seedFit = select(values.map(value => evaluate({ ...choice, [name]: value })));
        choice = seedFit.hyper;
      }
      const fit = fitMix(data, y, choice, seedFit.fit.a, searchState?.optimum, this.options, workspace);
      lap("mode");
      continuousFallbacks = fit.fallbacks;
      evaluated.clear();
      finalists = [evaluate(fit.optimum, fit.logPrior), evaluate(fit.center)];
      mix = { seed: choice, optimum: fit.optimum };
    } else {
      for (const hyper of this.refitCandidates()) evaluate(hyper);
    }

    // Python scores the 80-step result and continues that mode for the published posterior.
    // By default JS does the same, so it makes the choices the benchmark measured. With
    // retryUnconverged, competitive capped fits are refit before committing to the winner;
    // that can change the chosen setting relative to Python (off until benchmarked).
    let best = select(finalists);
    while (this.options.retryUnconverged) {
      const candidate = candidates.find(c => !c.fit.converged && !c.retried && c.evidence >= best.evidence - 1e-3);
      if (!candidate) break;
      const unit = data.unitDifferences(GpSpace.weights(candidate.hyper));
      for (let i = 0; i < Kg.length; i++) Kg[i] = unit[i] * candidate.hyper.scale ** 2;
      lap("kernel");
      candidate.fit = retryMode(Kg, y, candidate.fit, candidate.hyper.lapse, workspace);
      candidate.retried = true;
      lap("mode");
      Object.assign(candidate, refitScore(Kg, candidate.fit, this.evidence, candidate.ep));
      lap("evidence");
      best = select(finalists);
    }
    return {
      T, chosen: best.hyper, timing,
      ...(mix && { searchState: mix }),
      mode: best.fit.a, score: best.evidence,
      fallbacks: continuousFallbacks + candidates.filter(c => c.fellBack).length,
      candidates: candidates.map(({ hyper, evidence, fellBack, method, fit, ep, rank, retried }) => ({
        hyper, evidence, fellBack, method, converged: fit.converged, residual: fit.residual, retried,
        ...(this.evidence === "ep" && { epConverged: ep?.converged ?? false, epSweeps: ep?.sweeps ?? 0, rank }),
      })),
    };
  }

  _applyRefit({ mode, score, fallbacks, ...refit }) {
    const started = gpClock();
    this.evidenceFallbacks += fallbacks;
    this._lapseNow = refit.chosen.lapse;
    this._setHyper(refit.chosen);
    // The prefix's mode and EP evidence are for a different data set. Rebuild
    // a lagged posterior from zero and report Fisher evidence on all its votes.
    if (this.T > refit.T) this._rebuild(null, undefined, "fisher");
    else this._rebuild(mode, this.evidence === "ep" ? score : undefined);
    this.lastRefit = { ...refit, timing: { ...refit.timing, posterior: gpClock() - started } };
    this.refitApplications.push({ refitAt: refit.T, appliedAt: this.T });
  }

  // KA for every comparison under the current setting, then the posterior at `warm`
  // (Model._set_members).
  _rebuild(warm, refitEvidence, evidence = this.evidence) {
    const T = this.y.length;
    this._capacity = 0;
    this._ensureCapacity(T, false);
    const cache = new Map();
    for (let t = 0; t < T; t++) this._setColumn(t, this.first[t], this.second[t], cache);
    this.posterior = this._posterior(warm, refitEvidence === undefined ? evidence : "fisher");
    if (refitEvidence !== undefined) this.posterior.evidence = refitEvidence;
    if (this.posterior.fellBack) this.evidenceFallbacks += 1;
  }

  // With a refit lag, each application rebuilds the posterior from zero, so the state after
  // `comparisons` depends only on the last refit applied by then and on the refits still
  // pending. Record the history up to the comparison before that application without
  // updates, and schedule only those refits. startRefit(prefixLength) works as in _append.
  // Returns how many comparisons were recorded (0 if no refit applies yet). Superseded
  // refits are skipped, so evidenceFallbacks and refitApplications omit them.
  _recordLagPrefix(comparisons, startRefit) {
    if (this.T) throw new Error("the lag prefix needs a model with no comparisons yet");
    const lag = this.options.refitLag;
    let last = 0;
    for (const at of REFIT_AT) if (at + lag <= comparisons.length && at > last) last = at;
    // Learned mix needs all earlier search results to reproduce the profile and optimizer starts.
    if (!lag || !last || this.options.learnMix) return 0;
    const recordTo = last + lag - 1;
    for (let i = 0; i < recordTo; i++) {
      this._record(...comparisons[i]);
      if (this.T >= last && REFIT_AT.has(this.T)) {
        let getResult;
        if (startRefit) {
          getResult = startRefit(this.T);
        } else {
          const selection = this._selectRefit();
          getResult = () => selection;
        }
        this._pendingRefits.push({ at: this.T, getResult });
      }
    }
    return recordTo;
  }

  restore(comparisons) {
    if (this.T) throw new Error("restore needs a model with no comparisons yet");
    validateComparisons(comparisons, this.space.n);
    if (this.options.refitLag || this.options.learnMix) {
      const start = this._recordLagPrefix(comparisons);
      for (let i = start; i < comparisons.length; i++) this._append(...comparisons[i]);
      return this;
    }
    // With zero lag, the last refit resets the warm-start chain. Skipping
    // earlier refits also skips their evidence fallback counts.
    const total = comparisons.length;
    let last = 0;
    for (const at of REFIT_AT) if (at <= total && at > last) last = at;
    for (let i = 0; i < last; i++) this._record(...comparisons[i]);
    if (last) this.refit();
    for (let i = last; i < total; i++) this._append(...comparisons[i]);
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
