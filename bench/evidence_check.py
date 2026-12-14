"""Compare refit evidence on tune listeners with random pairs and a fixed GP shape.

Each output row covers one listener, true lapse and comparison count. Case
seeds are independent of sharding. The smaller datasets are prefixes of the
larger ones, and true-lapse variants share pairs and answer uniforms.
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from itertools import product
from multiprocessing import Pool as Workers
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.special import gammaln, log_ndtr, logsumexp, ndtr, ndtri_exp

from .ep import fit_ep
from .listeners import FAMILIES, SIGNAL_TO_NOISE, make_listener
from .model import FALLBACK_PENALTY, LAPSES, SCALES, Kernels, _Data, _evidence_at_mode, _fit_mode
from .run import burst_arguments, listener_seed_sequence
from .voices import load_pool

DEFAULT_FAMILIES = ("monotone", "peak", "multi", "null", "offpca")
TRUE_LAPSES = (0.0, 0.03, 0.08, 0.15)
TRIALS = (40, 100, 200)
METHODS = ("reference", "hessian", "fisher", "ep")
_state = {}


def _log_probit(z, lapse):
    return log_ndtr(z) if lapse == 0 else np.log(lapse / 2 + (1 - lapse) * ndtr(z))


class _SequentialProposal:
    """Use EP for future likelihoods and tilt each current conditional exactly.

    In triangular order, earlier sites are fixed by the draw so far. Divide
    out the current Gaussian site and insert the true lapse-probit factor.
    The resulting conditional is a mixture of its Gaussian cavity and a
    Gaussian conditioned on a noisy positive sign. If the GP is singular,
    only independent rows are tilted and all factors still enter the target.
    """

    def __init__(self, ep, y, lapse):
        self.lapse = lapse
        self.basis = y[:, None] * ep.basis
        projection = self.basis @ ep.root
        dimension = len(ep.mean)
        if dimension == len(y):
            rotation, _ = qr(projection.T)
            self.order = np.arange(dimension)
        else:
            rotation, _, order = qr(projection.T, pivoting=True)
            self.order = order[:dimension]
        triangle = projection[self.order] @ rotation
        rotation *= np.where(np.diag(triangle) < 0, -1, 1)
        self.rotation = rotation
        self.projection = projection @ rotation
        self.triangle = np.tril(self.projection[self.order])
        self.scale = self.triangle.diagonal()
        self.mean = self.basis @ ep.mean
        self.location = self.mean[self.order]
        site_linear = y[self.order] * ep.linear[self.order]
        self.fraction = 1 - self.scale**2 * ep.precision[self.order]
        self.shift = self.scale**2 * site_linear
        self.var = self.scale**2 / self.fraction
        self.spread = np.sqrt(1 + self.var)

    def draw(self, rng, count):
        coordinates = np.empty((len(self.scale), count))
        for i, (scale, location) in enumerate(zip(self.scale, self.location)):
            center = location + self.triangle[i, :i] @ coordinates[:i]
            cavity = (center - self.shift[i]) / self.fraction[i]
            z = cavity / self.spread[i]
            truncated = -ndtri_exp(np.log1p(-rng.random(count)) + log_ndtr(z))
            normal = rng.standard_normal(count)
            draw = cavity + (self.var[i] * truncated + np.sqrt(self.var[i]) * normal) / self.spread[i]
            if self.lapse:
                random_response = rng.random(count) < (self.lapse / 2) / (
                    self.lapse / 2 + (1 - self.lapse) * ndtr(z))
                draw[random_response] = cavity[random_response] + np.sqrt(self.var[i]) * normal[random_response]
            coordinates[i] = (draw - center) / scale
        return coordinates.T

    def log_density(self, coordinates, signed_g, log_likelihood):
        """Log density in the rotated standard EP coordinates."""
        values = signed_g[:, self.order]
        centers = values - coordinates * self.scale
        cavity = (centers - self.shift) / self.fraction
        log_norm = _log_probit(cavity / self.spread, self.lapse)
        log_kernel = -0.5 * (values - cavity)**2 / self.var
        constant = 0.5 * np.log(self.fraction / (2 * np.pi)).sum()
        return constant + (log_kernel + log_likelihood[:, self.order] - log_norm).sum(axis=1)


def importance_reference(ep, y, lapse, rng, *, min_samples, max_samples, target_se):
    """Estimate evidence from an iid mixture of EP-based and defensive draws.

    Use 90% sequential tilts, 7% EP Gaussian, 2% t8 with the same EP location and
    scale, and 1% prior to bound the weights. Evaluate the full mixture density
    for every draw. Report the delta-method log-evidence SE and target status.
    """
    mean, root = ep.mean, ep.root
    dimension = len(mean)
    if dimension == 0:
        return dict(log_evidence=float(-len(y) * np.log(2)), mc_se=0.0, samples=0,
                    ess=None, target_met=True)
    log_normalizer = -0.5 * dimension * np.log(2 * np.pi)
    log_det = np.log(np.diag(root)).sum()
    df = 8
    log_t_normalizer = (gammaln((df + dimension) / 2) - gammaln(df / 2)
                        - 0.5 * dimension * np.log(df * np.pi))
    proposal = _SequentialProposal(ep, y, lapse)
    rotated_root = root @ proposal.rotation
    totals = np.full(2, -np.inf)
    n = 0
    while n < max_samples:
        count = min(4096, max_samples - n)
        component = rng.random(count)
        tilted = component < 0.90
        tail = (component >= 0.97) & (component < 0.99)
        prior = component >= 0.99
        coordinates = rng.standard_normal((count, dimension))
        coordinates[tilted] = proposal.draw(rng, tilted.sum())
        coordinates[tail] *= np.sqrt(df / rng.chisquare(df, tail.sum()))[:, None]
        white = coordinates @ rotated_root.T + mean
        signed_g = coordinates @ proposal.projection.T + proposal.mean
        if prior.any():
            white[prior] = rng.standard_normal((prior.sum(), dimension))
            signed_g[prior] = white[prior] @ proposal.basis.T
            coordinates[prior] = solve_triangular(root, (white[prior] - mean).T).T @ proposal.rotation

        radius = np.einsum("ij,ij->i", coordinates, coordinates)
        log_p = log_normalizer - 0.5 * np.einsum("ij,ij->i", white, white)
        log_likelihood = _log_probit(signed_g, lapse)
        log_q = np.logaddexp(np.log(0.07) + log_normalizer - log_det - 0.5 * radius,
                             np.log(0.02) + log_t_normalizer - log_det
                             - 0.5 * (df + dimension) * np.log1p(radius / df))
        log_q = np.logaddexp(log_q, np.log(0.01) + log_p)
        log_q = np.logaddexp(log_q, np.log(0.90) - log_det
                             + proposal.log_density(coordinates, signed_g, log_likelihood))
        log_weights = log_likelihood.sum(axis=1) + log_p - log_q
        totals = np.logaddexp(totals, [logsumexp(log_weights), logsumexp(2 * log_weights)])
        n += count
        ess = min(n, np.exp(2 * totals[0] - totals[1]))
        se = np.sqrt((n / ess - 1) / (n - 1))
        if n >= min_samples and se <= target_se:
            break
    return dict(log_evidence=float(totals[0] - np.log(n)), mc_se=float(se), samples=n,
                ess=float(ess), target_met=bool(se <= target_se))


def _setup():
    pool = load_pool()
    _state.update(pool=pool, kernels=Kernels(pool.pcs))


def _candidate(Kg, y, lapse, scale, rng, sampling):
    start = perf_counter()
    mode = _fit_mode(Kg, y, None, lapse, fast=True)
    mode_seconds = perf_counter() - start
    scores = {}
    for method in ("fisher", "hessian"):
        start = perf_counter()
        value, observed = _evidence_at_mode(Kg, mode, method)
        fallback = "fisher" if method == "hessian" and observed is None else None
        scores[method] = dict(log_evidence=float(value), fallback=fallback,
                              seconds=mode_seconds + perf_counter() - start)

    start = perf_counter()
    try:
        ep = fit_ep(Kg, y, lapse)
    except np.linalg.LinAlgError:
        ep = None
    ep_seconds = perf_counter() - start
    if ep is not None and ep.converged:
        scores["ep"] = dict(log_evidence=ep.log_evidence, fallback=None, seconds=ep_seconds)
    else:
        hessian = scores["hessian"]
        scores["ep"] = dict(log_evidence=hessian["log_evidence"],
                            fallback=hessian["fallback"] or "hessian",
                            seconds=ep_seconds + hessian["seconds"])
    start = perf_counter()
    # A constant likelihood leaves the prior Gaussian as the starting proposal.
    proposal = fit_ep(Kg, y, 1.0) if ep is None else ep
    scores["reference"] = importance_reference(proposal, y, lapse, rng, **sampling)
    scores["reference"]["proposal"] = "prior" if ep is None else "ep"
    scores["reference"]["seconds"] = ep_seconds + perf_counter() - start
    return dict(lapse=lapse, scale=scale, scores=scores,
                mode_residual=float(np.max(np.abs(Kg @ mode[3] - mode[1]))))


def _result(candidates):
    def score(candidate, method):
        result = candidate["scores"][method]
        penalty = FALLBACK_PENALTY if result.get("fallback") == "fisher" else 0
        return result["log_evidence"] - penalty

    winner = max(candidates, key=lambda candidate: score(candidate, "reference"))
    best = winner["scores"]["reference"]
    results = {}
    for method in METHODS:
        pick = max(candidates, key=lambda candidate: score(candidate, method))
        reference = pick["scores"]["reference"]
        results[method] = dict(
            lapse=pick["lapse"], scale=pick["scale"], match=pick is winner,
            regret=best["log_evidence"] - reference["log_evidence"],
            regret_mc_se=0.0 if pick is winner else float(np.hypot(best["mc_se"], reference["mc_se"])),
            seconds_per_candidate=float(np.mean([c["scores"][method]["seconds"] for c in candidates])),
            fallbacks=sum(c["scores"][method].get("fallback") is not None for c in candidates),
        )
    # A pairwise Monte Carlo resolution flag for the point-estimate winner.
    # This is descriptive, with no multiple-comparison correction.
    challengers = [c["scores"]["reference"] for c in candidates if c is not winner]
    resolved = all(best["log_evidence"] - ref["log_evidence"]
                   > 1.96 * np.hypot(best["mc_se"], ref["mc_se"]) for ref in challengers)
    return results, resolved


def _case(job):
    family, snr_index, rep, true_lapse, trial, sampling = job
    pool, kernels = _state["pool"], _state["kernels"]
    seed = listener_seed_sequence(family, snr_index, rep, "tune")
    listener_seed, pair_seed, offset_seed, answer_seed, reference_seed = seed.spawn(5)
    snr = SIGNAL_TO_NOISE[snr_index]
    listener = make_listener(family, snr, pool, listener_seed, trial)
    listener.lapse = true_lapse
    listener.drift_size = listener.position_bias = listener.fatigue = 0.0
    n = kernels.n
    first = np.random.default_rng(pair_seed).integers(n, size=trial)
    second = (first + np.random.default_rng(offset_seed).integers(1, n, size=trial)) % n
    probabilities = listener.probability_first(first, second, trial)
    y = np.where(np.random.default_rng(answer_seed).random(trial) < probabilities, 1.0, -1.0)
    data = _Data(first, second, y)
    shape = kernels.default("gp")
    del shape["scale"]
    unit = data.sandwich(kernels.columns("gp", shape, data.index)[data.index])
    grid = list(product(LAPSES, SCALES))
    seeds = np.random.SeedSequence(reference_seed.entropy,
                                   spawn_key=(*reference_seed.spawn_key, trial)).spawn(len(grid))
    candidates = [_candidate(scale**2 * unit, y, lapse, scale, np.random.default_rng(rng_seed), sampling)
                  for (lapse, scale), rng_seed in zip(grid, seeds)]
    results, resolved = _result(candidates)
    return dict(seed_set="tune", family=family, snr_index=snr_index, snr=snr, rep=rep,
                true_lapse=true_lapse, trial=trial, shape=shape, sampling=sampling,
                reference_winner_resolved=resolved, methods=results, candidates=candidates)


def summarize(paths):
    groups = defaultdict(list)
    for path in paths:
        with path.open() as rows:
            for line in rows:
                if line.strip():
                    row = json.loads(line)
                    groups[row["trial"], row["true_lapse"]].append(row)
    print("| Method | T | True lapse | Cases | Match | Mean regret | P90 regret | Mean lapse |"
          " Mean scale | Ref. scale | s/candidate |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (trial, true_lapse), rows in sorted(groups.items()):
        ref_scale = np.mean([row["methods"]["reference"]["scale"] for row in rows])
        for method in METHODS:
            picks = [row["methods"][method] for row in rows]
            match, regret, lapse, scale, seconds = (
                np.array([pick[key] for pick in picks])
                for key in ("match", "regret", "lapse", "scale", "seconds_per_candidate"))
            print(f"| {method} | {trial} | {true_lapse:.2f} | {len(rows)} | {match.mean():.0%} |"
                  f" {regret.mean():.4f} | {np.quantile(regret, 0.9):.4f} | {lapse.mean():.3f} |"
                  f" {scale.mean():.3f} | {ref_scale:.3f} | {seconds.mean():.5f} |")
    rows = [row for group in groups.values() for row in group]
    if rows:
        estimates = [candidate["scores"]["reference"] for row in rows for candidate in row["candidates"]]
        met = sum(estimate["target_met"] for estimate in estimates)
        resolved = sum(row["reference_winner_resolved"] for row in rows)
        ses = [estimate["mc_se"] for estimate in estimates]
        print(f"\nReference SE target met for {met}/{len(estimates)} candidates. "
              f"Median SE {np.median(ses):.4f}, max SE {max(ses):.4f}. "
              f"Reference winner resolved in {resolved}/{len(rows)} cases.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=DEFAULT_FAMILIES)
    parser.add_argument("--snr", nargs="+", type=int, choices=range(len(SIGNAL_TO_NOISE)),
                        default=(0, 3), help="indices into SIGNAL_TO_NOISE")
    parser.add_argument("--lapses", nargs="+", type=float, choices=TRUE_LAPSES, default=TRUE_LAPSES)
    parser.add_argument("--trials", nargs="+", type=int, default=TRIALS)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--first-rep", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--min-samples", type=int, default=8192)
    parser.add_argument("--max-samples", type=int, default=65536)
    parser.add_argument("--target-se", type=float, default=0.02)
    parser.add_argument("--summarize", type=Path, nargs="+")
    args = parser.parse_args(burst_arguments(sys.argv[1:] if argv is None else argv))
    if args.summarize:
        summarize(args.summarize)
        return
    if args.out is None:
        parser.error("--out is required when running the diagnostic")
    if min(args.reps, args.workers, *args.trials) < 1 or args.first_rep < 0:
        parser.error("need positive reps, workers and trials, and first rep >= 0")
    if (not 2 <= args.min_samples <= args.max_samples
            or not np.isfinite(args.target_se) or args.target_se <= 0):
        parser.error("need 2 <= min samples <= max samples, and a positive finite SE target")
    sampling = dict(min_samples=args.min_samples, max_samples=args.max_samples, target_se=args.target_se)
    cases = product(dict.fromkeys(args.families), dict.fromkeys(args.snr),
                    range(args.first_rep, args.first_rep + args.reps), dict.fromkeys(args.lapses),
                    dict.fromkeys(args.trials))
    jobs = [(*case, sampling) for case in cases]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as output:
        if args.workers == 1:
            _setup()
            _write(output, map(_case, jobs))
        else:
            with Workers(min(args.workers, len(jobs)), initializer=_setup) as workers:
                _write(output, workers.imap_unordered(_case, jobs))


def _write(output, rows):
    for row in rows:
        output.write(json.dumps(row, allow_nan=False) + "\n")
        output.flush()


if __name__ == "__main__":
    main()
