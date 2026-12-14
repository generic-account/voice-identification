"""Write Python reference outputs for the browser GP port (web/gp.mjs).

Default: synthetic pools only, written to tests/fixtures/ (committed; no data/ content):

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m bench.export_parity

Real pool (never commit the output; keep it in a scratch folder):

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m bench.export_parity \
        --voices data/explorer/voices.json --out "$TMPDIR/gp-parity-real.json"
    node scripts/check_gp_parity.mjs data/explorer/voices.json "$TMPDIR/gp-parity-real.json"

Use --refit-lag K with --voices to export just the lagged EP case, at every comparison.

Each model case holds a seeded comparison sequence and, at checkpoints (refits included), the
chosen hyperparameters, the evidence of every refit grid candidate in evaluation order, the
posterior mean, pair variances and choice probabilities for fixed pairs, a covariance block,
the posterior evidence, the lapse and the count of Fisher fallbacks.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, ndtr

from bench import model as gp
from bench.ep import fit_ep
from bench.voices import load_pool, normal_scores, standardize

FIXTURES = Path("tests/fixtures")
CHECKPOINTS = (3, 9, 10, 15, 20, 30, 37, 45, 60, 64)
REAL_CHECKPOINTS = (10, 30, 45, 100, 137, 200)
COVARIANCE_VOICES = (0, 3, 7, 11, 19)


def small_pool(seed=20261214, n=40, d=10):
    rng = np.random.default_rng(seed)
    return np.round(rng.normal(size=(n, d)) * np.linspace(2.0, 0.5, d), 4)


def shaped_pool(seed=857, n=857):
    """Like the real pool: 10 components with PCA-like variance shares and heavy-ish tails."""
    rng = np.random.default_rng(seed)
    shares = np.array([0.23, 0.11, 0.07, 0.07, 0.05, 0.04, 0.035, 0.03, 0.025, 0.02])
    return np.round(rng.standard_t(5, size=(n, 10)) * np.sqrt(shares * 88), 4)


def make_comparisons(pcs, count, seed, strength=1.0, noise=1.0, flip=0.0):
    rng = np.random.default_rng(seed)
    n = len(pcs)
    z = (pcs - pcs.mean(axis=0)) / pcs.std(axis=0)
    bump = np.exp(-0.5 * ((z[:, 1] - 0.5) ** 2 + z[:, 3] ** 2))
    taste = strength * (0.8 * z[:, 0] - 0.5 * z[:, 2] + 1.5 * bump)
    out = []
    for _ in range(count):
        first = int(rng.integers(n))
        second = int((first + rng.integers(1, n)) % n)
        chose = bool(taste[first] - taste[second] + noise * rng.normal() > 0)
        if rng.random() < flip:
            chose = not chose
        out.append([first, second, chose])
    return out


def fixed_pairs(n, seed, count=40):
    rng = np.random.default_rng(seed)
    first = rng.integers(n, size=count)
    second = (first + rng.integers(1, n, size=count)) % n
    first[0], second[0] = 0, 1
    return first, second


class Recorder:
    """Record the grid scores and the final posterior's Laplace evidence call."""

    def __init__(self, model):
        self.model = model
        self.calls = []
        self.scores = []
        self.original = gp._evidence_at_mode
        self.original_score = model._refit_score
        self.original_continuous = model._fit_continuous
        self.mix = None

    def __call__(self, Kg, fit, evidence, on_fallback=None, fisher_factor=None):
        fell = []

        def hook():
            fell.append(1)
            if on_fallback is not None:
                on_fallback()

        value, factor = self.original(Kg, fit, evidence, hook, fisher_factor)
        _, g, _, gradient, _ = fit
        negative = int(np.sum(gradient * (g + gradient) < 0))
        self.calls.append(dict(evidence=float(value), fell_back=bool(fell), negative=negative,
                               method="fisher" if fell else evidence,
                               signed=evidence == "hessian" and negative > 0 and not fell))
        return value, factor

    def score(self, Kg, y, lapse, fit):
        calls = len(self.calls)
        fallbacks = self.model.evidence_fallbacks
        evidence = self.original_score(Kg, y, lapse, fit)
        fell_back = self.model.evidence_fallbacks > fallbacks
        call = self.calls[-1] if len(self.calls) > calls else None
        method = self.model.evidence if call is None else call["method"]
        self.scores.append(dict(evidence=float(evidence), fell_back=fell_back, method=method,
                                negative=call["negative"] if call else 0))
        return evidence

    def continuous(self, data, base, warm):
        theta, center, sd, lower, upper = self.original_continuous(data, base, warm)
        self.mix = dict(seed=base, optimum=self.model._from_theta(theta, base))
        return theta, center, sd, lower, upper

    def __enter__(self):
        gp._evidence_at_mode = self
        self.model._refit_score = self.score
        if self.model.options["learn_mix"]:
            self.model._fit_continuous = self.continuous
        return self

    def __exit__(self, *exc):
        gp._evidence_at_mode = self.original
        del self.model._refit_score
        if self.model.options["learn_mix"]:
            del self.model._fit_continuous


def grid(kernels, model):
    """The discrete refit grid in Model._refit_options evaluation order."""
    options = model.options
    lapses = options["lapses"] if options["lapse"] == "fit" else (model._lapse_now,)
    extra = {"split": 0.5} if options["inputs"] == "pc10+raw" else {}
    out = []
    for shape in kernels.shapes("gp"):
        for scale, lapse in product(gp.SCALES, lapses):
            out.append({"lapse": float(lapse), "linear": gp.LINEAR_SHARE, **extra, **shape, "scale": scale})
    return out


def run_case(name, pcs, options, comparisons, checkpoints, pair_seed, *, raw=None, raw_names=None):
    kernels = gp.Kernels(pcs, raw, raw_names=raw_names)
    model = gp.Model(kernels, "gp", **options)
    pf, ps = fixed_pairs(len(pcs), pair_seed)
    sub = np.array([v for v in COVARIANCE_VOICES if v < len(pcs)])
    out = []
    negative_seen = 0
    lag = model.refit_lag
    for T, comparison in enumerate(comparisons, 1):
        refit = T in gp.Model.REFIT_AT
        candidates = grid(kernels, model) if refit and not options.get("learn_mix") else []
        with Recorder(model) as recorder:
            model.add(*comparison)
        if (recorder.mix is None and len(recorder.scores) != len(candidates)) or not recorder.calls:
            raise RuntimeError(f"{name} T={T}: expected {len(candidates)} grid scores and a posterior call")
        negative_seen += sum(call["signed"] for call in recorder.calls)
        scored = [dict(hyper=hyper, **score) for hyper, score in zip(candidates, recorder.scores)]
        if candidates:
            best = max(scored, key=lambda item: item["evidence"])  # first maximum, as the stable sort
            selected = model._pending_refits[-1][1] if lag else model.hyper
            if best["hyper"] != selected:
                raise RuntimeError(f"{name} T={T}: grid order does not reproduce {selected}")
        if T not in checkpoints:
            continue
        post = model.posterior
        variance = post.pair_variance(pf, ps)            # before covariance(): formula path
        probability = post.choice_probability(pf, ps)
        covariance = post.covariance()[np.ix_(sub, sub)]
        out.append(dict(
            T=T, refit=refit, hyper=dict(model.hyper), lapse=float(model.lapse),
            evidence=float(post.evidence), fell_back=recorder.calls[-1]["fell_back"],
            evidence_fallbacks=model.evidence_fallbacks, mean=post.mean.tolist(),
            pair_variance=variance.tolist(), choice_probability=probability.tolist(),
            covariance=covariance.tolist(), candidates=scored,
        ))
        if recorder.mix is not None:
            out[-1]["mix"] = recorder.mix
    case = dict(name=name, options=options, comparisons=comparisons, pairs=[pf.tolist(), ps.tolist()],
                covariance_voices=sub.tolist(), checkpoints=out, negative_curvature_fits=negative_seen)
    if lag:
        case["refit_applications"] = model.refit_applications
    return case


def lagged_case(name, pcs, lag, count, seed, pair_seed):
    return run_case(f"{name}-ep-lag-{lag}", pcs, dict(lapse=0.04, evidence="ep", refit_lag=lag),
                    make_comparisons(pcs, count, seed), range(1, count + 1), pair_seed)


def special_functions():
    x = np.concatenate([np.linspace(-40, 12, 105), [-1.0, -0.999, 0.0, 0.70710678, 1e-8, -6.5, 8.2]])
    return dict(x=x.tolist(), ndtr=ndtr(x).tolist(), log_ndtr=log_ndtr(x).tolist())


def likelihood_cases():
    g = np.linspace(-9, 9, 31)
    y = np.where(np.arange(len(g)) % 3 == 0, -1.0, 1.0)
    out = []
    for lapse in gp.LAPSES:
        log_p, gradient, fisher = gp.likelihood_terms(g, y, float(lapse))
        out.append(dict(lapse=float(lapse), g=g.tolist(), y=y.tolist(), log_p=float(log_p),
                        gradient=gradient.tolist(), fisher=fisher.tolist()))
    return out


def factor_cases():
    rng = np.random.default_rng(5)
    B = rng.normal(size=(6, 6))
    cases = [
        (np.array([[3.0, 1.0], [1.0, 2.0]]), np.array([0.5, -0.15])),
        (np.eye(2) * 100, None),   # two negative eigenvalues: positive determinant, not PD
        (B @ B.T / 6, np.array([0.8, -0.05, 0.3, 0.6, -0.02, 0.1])),
        (B @ B.T / 6, np.array([0.8, 0.05, 0.3, 0.6, 0.02, 0.1])),
        (B @ B.T / 6, np.array([0.8, -0.9, 0.3, 0.6, -0.7, 0.1])),
    ]
    out = []
    for Kg, curvature in cases:
        if curvature is None:
            g = np.full(2, -3.0)
            _, gradient, _ = gp.likelihood_terms(g, np.ones(2), 0.15)
            curvature = gradient * (g + gradient)
        try:
            half = float(gp._ObservedFactor(Kg, curvature).half_logdet)
        except np.linalg.LinAlgError:
            half = None
        out.append(dict(Kg=Kg.tolist(), curvature=curvature.tolist(), half_logdet=half))
    return out


def laplace_cases():
    rng = np.random.default_rng(11)
    B = rng.normal(size=(8, 8))
    cases = [
        (np.full((10, 10), 16.0), np.array([1.0] * 9 + [-1.0]), 0.15),
        (np.array([[8.0]]), np.array([1.0]), 0.15),
        (B @ B.T / 4 + 0.1 * np.eye(8), np.where(rng.random(8) < 0.6, 1.0, -1.0), 0.0),
        (B @ B.T / 4 + 0.1 * np.eye(8), np.where(rng.random(8) < 0.6, 1.0, -1.0), 0.04),
    ]
    out = []
    for Kg, y, lapse in cases:
        for evidence in ("fisher", "hessian"):
            a, gradient, root, L, value = gp.laplace(Kg, y, lapse=lapse, fast=True, evidence=evidence)
            out.append(dict(Kg=Kg.tolist(), y=y.tolist(), lapse=lapse, evidence_kind=evidence,
                            a=a.tolist(), gradient=gradient.tolist(), evidence=float(value)))
    return out


def ep_cases():
    # A surprising choice at the end yields a tilted variance increase (negative
    # site precision). Compare both the sweep-cap result and the converged result.
    Kg = np.full((10, 10), 16.0)
    y = np.array([1.0] * 9 + [-1.0])
    out = []
    for max_sweeps in (1, 80):
        fit = fit_ep(Kg, y, 0.04, max_sweeps=max_sweeps)
        out.append(dict(Kg=Kg.tolist(), y=y.tolist(), lapse=0.04, max_sweeps=max_sweeps,
                        evidence=fit.log_evidence, converged=bool(fit.converged),
                        rank=fit.basis.shape[1]))
    return out


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(f"wrote {path} ({path.stat().st_size // 1024} KB)")


def synthetic():
    pcs = small_pool()
    ep_options = dict(lapse=0.04, evidence="ep")
    cases = [
        run_case("pilot-lapse-0.04-fisher", pcs, dict(lapse=0.04, evidence="fisher"),
                 make_comparisons(pcs, 64, seed=1), CHECKPOINTS, pair_seed=101),
        run_case("lapse-fit-hessian", pcs, dict(lapse="fit", evidence="hessian"),
                 make_comparisons(pcs, 64, seed=2), CHECKPOINTS, pair_seed=102),
        run_case("negative-curvature-lapse-0.15-hessian", pcs, dict(lapse=0.15, evidence="hessian"),
                 make_comparisons(pcs, 64, seed=13, strength=6.0, noise=0.3, flip=0.1),
                 CHECKPOINTS, pair_seed=103),
        run_case("small-lapse-0.04-ep", pcs, ep_options,
                 make_comparisons(pcs, 64, seed=7), CHECKPOINTS, pair_seed=107),
        run_case("repeated-pair-lapse-0.04-ep", pcs, ep_options,
                 [[0, 1, i % 7 != 6] for i in range(31)], (9, 10, 20, 30, 31), pair_seed=108),
        *[lagged_case("small", pcs, lag, 29, seed=7, pair_seed=111) for lag in (3, 8)],
    ]
    if cases[2]["negative_curvature_fits"] == 0:
        raise RuntimeError("the negative-curvature case produced no signed factorization; change its seed")
    write(FIXTURES / "gp-parity-small.json", dict(
        source="bench/export_parity.py", pcs=pcs.tolist(), cases=cases,
        special=special_functions(), likelihood=likelihood_cases(), factor=factor_cases(),
        laplace=laplace_cases(), ep=ep_cases()))
    shaped = shaped_pool()
    write(FIXTURES / "gp-parity-shaped.json", dict(
        source="bench/export_parity.py", pcs=shaped.tolist(), cases=[
            run_case("shaped-857-lapse-fit-hessian", shaped, dict(lapse="fit", evidence="hessian"),
                     make_comparisons(shaped, 100, seed=4), (10, 30, 45, 55, 80, 100), pair_seed=104),
            run_case("shaped-857-lapse-0.04-ep", shaped, ep_options,
                     make_comparisons(shaped, 100, seed=9), (10, 30, 45, 55, 80, 100), pair_seed=109),
            *[lagged_case("shaped-857", shaped, lag, 29, seed=9, pair_seed=112) for lag in (3, 8)],
        ]))


def synthetic_raw(pcs):
    rng = np.random.default_rng(123)
    measurements = np.round(rng.normal(size=(len(pcs), 16)), 1)  # include ties
    raw_names = ["Loudness, mean", *[f"Measurement {i}" for i in range(1, measurements.shape[1])]]
    raw = standardize(np.column_stack([normal_scores(column) for column in measurements.T]))
    rows = np.column_stack([pcs, measurements]).tolist()
    axes = ([dict(group="PCA", label=f"PC{i + 1}") for i in range(pcs.shape[1])]
            + [dict(group="Measurements", label=name) for name in raw_names])
    voices = [dict(id=str(i), values={"rainbow" if i % 2 else "grandfather": row})
              for i, row in enumerate(rows)]
    voices.insert(1, dict(id="missing", values={"grandfather": [None, *rows[0][1:]], "rainbow": rows[0]}))
    options = dict(lapse=0.04, evidence="ep", inputs="pc10+raw")
    comparisons = make_comparisons(pcs, 64, seed=23)
    cases = [
        run_case("small-pc10+raw-ep", pcs, options, comparisons, CHECKPOINTS, pair_seed=113,
                 raw=raw, raw_names=raw_names),
        run_case("small-pc10+raw-ep-lag-3", pcs, {**options, "refit_lag": 3}, comparisons[:23],
                 range(1, 24), pair_seed=114, raw=raw, raw_names=raw_names),
    ]
    for lag in (0, 3):
        refits = {at for at in gp.Model.REFIT_AT if at + lag <= len(comparisons)}
        checkpoints = set(CHECKPOINTS) | refits | {at + lag for at in refits}
        cases.append(run_case(f"small-pc10+raw-ep-mix-lag-{lag}", pcs,
                              {**options, "learn_mix": True, "refit_lag": lag}, comparisons,
                              checkpoints, pair_seed=115,
                              raw=raw, raw_names=raw_names))
    write(FIXTURES / "gp-parity-raw.json", dict(
        source="bench/export_parity.py", explorer=dict(axes=axes, voices=voices),
        raw=raw.tolist(), raw_names=raw_names, cases=cases))


def real_raw(voices, out, learn_mix=False):
    pool = load_pool(voices)
    options = dict(lapse=0.04, evidence="ep", inputs="pc10+raw")
    if learn_mix:
        options["learn_mix"] = True
    checkpoints = gp.Model.REFIT_AT if learn_mix else (100,)
    case = run_case("real-pc10+raw-ep" + ("-mix" if learn_mix else ""), pool.pcs, options,
                    make_comparisons(pool.pcs, 100, seed=5), checkpoints, pair_seed=110,
                    raw=pool.raw, raw_names=pool.raw_names)
    write(Path(out), dict(ids=pool.ids, pcs=pool.pcs.tolist(), raw=pool.raw.tolist(),
                          raw_names=pool.raw_names, cases=[case]))


def real(voices, out, lag=None):
    pool = load_pool(voices)
    pcs = pool.pcs
    cases = [lagged_case("real", pcs, lag, 200, seed=5, pair_seed=110)] if lag else [
        run_case("real-lapse-0.04-fisher", pcs, dict(lapse=0.04, evidence="fisher"),
                 make_comparisons(pcs, 200, seed=5), REAL_CHECKPOINTS, pair_seed=105),
        run_case("real-lapse-fit-hessian", pcs, dict(lapse="fit", evidence="hessian"),
                 make_comparisons(pcs, 200, seed=6), REAL_CHECKPOINTS, pair_seed=106),
        run_case("real-lapse-0.04-ep", pcs, dict(lapse=0.04, evidence="ep"),
                 make_comparisons(pcs, 200, seed=5), REAL_CHECKPOINTS, pair_seed=110),
    ]
    write(Path(out), dict(source=str(voices), ids=list(pool.ids), pcs=pcs.tolist(), cases=cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--voices", help="real voices.json: write a real-pool reference to --out")
    parser.add_argument("--out", help="output path for --voices (outside the repo; never commit it)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--raw", action="store_true", help="export only real-pool pc10+raw parity")
    modes.add_argument("--rawmix", action="store_true", help="export real-pool learned mix parity through T=100")
    parser.add_argument("--refit-lag", type=int, help="export only a lagged real-pool EP case")
    args = parser.parse_args()
    if args.refit_lag is not None and (not args.voices or args.refit_lag < 1):
        parser.error("--refit-lag needs --voices and a positive integer")
    if (args.raw or args.rawmix) and (not args.voices or args.refit_lag is not None):
        parser.error("--raw/--rawmix needs --voices and cannot be combined with --refit-lag")
    if args.voices:
        if not args.out:
            parser.error("--voices needs --out")
        if args.raw or args.rawmix:
            real_raw(args.voices, args.out, args.rawmix)
        else:
            real(args.voices, args.out, args.refit_lag)
    else:
        synthetic()
        synthetic_raw(small_pool())


if __name__ == "__main__":
    main()
