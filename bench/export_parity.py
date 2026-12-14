"""Write Python reference outputs for the browser GP port (web/gp.mjs).

Default: synthetic pools only, written to tests/fixtures/ (committed; no data/ content):

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m bench.export_parity

Real pool (never commit the output; keep it in a scratch folder):

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m bench.export_parity \
        --voices data/explorer/voices.json --out "$TMPDIR/gp-parity-real.json"
    node scripts/check_gp_parity.mjs data/explorer/voices.json "$TMPDIR/gp-parity-real.json"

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
from bench.voices import load_pool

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
    """Records every evidence evaluation made through gp._evidence_at_mode."""

    def __init__(self):
        self.calls = []
        self.original = gp._evidence_at_mode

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
                               signed=evidence == "hessian" and negative > 0 and not fell))
        return value, factor

    def __enter__(self):
        self.calls = []
        gp._evidence_at_mode = self
        return self

    def __exit__(self, *exc):
        gp._evidence_at_mode = self.original


def grid(kernels, model):
    """The discrete refit grid in Model._refit_options evaluation order."""
    options = model.options
    lapses = options["lapses"] if options["lapse"] == "fit" else (model._lapse_now,)
    out = []
    for shape in kernels.shapes("gp"):
        for scale, lapse in product(gp.SCALES, lapses):
            out.append({"lapse": float(lapse), "linear": gp.LINEAR_SHARE, **shape, "scale": scale})
    return out


def run_case(name, pcs, options, comparisons, checkpoints, pair_seed):
    kernels = gp.Kernels(pcs)
    model = gp.Model(kernels, "gp", **options)
    pf, ps = fixed_pairs(len(pcs), pair_seed)
    sub = np.array([v for v in COVARIANCE_VOICES if v < len(pcs)])
    out = []
    negative_seen = 0
    for T, comparison in enumerate(comparisons, 1):
        refit = T in gp.Model.REFIT_AT
        candidates = grid(kernels, model) if refit else []
        with Recorder() as recorder:
            model.add(*comparison)
        if len(recorder.calls) != len(candidates) + 1:
            raise RuntimeError(f"{name} T={T}: expected {len(candidates) + 1} evidence calls, "
                               f"saw {len(recorder.calls)}")
        negative_seen += sum(call["signed"] for call in recorder.calls)
        scored = []
        for hyper, call in zip(candidates, recorder.calls):
            evidence = call["evidence"] - (gp.FALLBACK_PENALTY if call["fell_back"] else 0.0)
            scored.append(dict(hyper=hyper, evidence=evidence, fell_back=call["fell_back"],
                               negative=call["negative"]))
        if refit:
            best = max(scored, key=lambda item: item["evidence"])  # first maximum, as the stable sort
            if best["hyper"] != model.hyper:
                raise RuntimeError(f"{name} T={T}: grid order does not reproduce {model.hyper}")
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
    return dict(name=name, options=options, comparisons=comparisons, pairs=[pf.tolist(), ps.tolist()],
                covariance_voices=sub.tolist(), checkpoints=out, negative_curvature_fits=negative_seen)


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


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(f"wrote {path} ({path.stat().st_size // 1024} KB)")


def synthetic():
    pcs = small_pool()
    cases = [
        run_case("pilot-lapse-0.04-fisher", pcs, dict(lapse=0.04, evidence="fisher"),
                 make_comparisons(pcs, 64, seed=1), CHECKPOINTS, pair_seed=101),
        run_case("lapse-fit-hessian", pcs, dict(lapse="fit", evidence="hessian"),
                 make_comparisons(pcs, 64, seed=2), CHECKPOINTS, pair_seed=102),
        run_case("negative-curvature-lapse-0.15-hessian", pcs, dict(lapse=0.15, evidence="hessian"),
                 make_comparisons(pcs, 64, seed=13, strength=6.0, noise=0.3, flip=0.1),
                 CHECKPOINTS, pair_seed=103),
    ]
    if cases[2]["negative_curvature_fits"] == 0:
        raise RuntimeError("the negative-curvature case produced no signed factorization; change its seed")
    write(FIXTURES / "gp-parity-small.json", dict(
        source="bench/export_parity.py", pcs=pcs.tolist(), cases=cases,
        special=special_functions(), likelihood=likelihood_cases(), factor=factor_cases(),
        laplace=laplace_cases()))
    shaped = shaped_pool()
    write(FIXTURES / "gp-parity-shaped.json", dict(
        source="bench/export_parity.py", pcs=shaped.tolist(), cases=[
            run_case("shaped-857-lapse-fit-hessian", shaped, dict(lapse="fit", evidence="hessian"),
                     make_comparisons(shaped, 100, seed=4), (10, 30, 45, 55, 80, 100), pair_seed=104),
        ]))


def real(voices, out):
    pool = load_pool(voices)
    pcs = pool.pcs
    cases = [
        run_case("real-lapse-0.04-fisher", pcs, dict(lapse=0.04, evidence="fisher"),
                 make_comparisons(pcs, 200, seed=5), REAL_CHECKPOINTS, pair_seed=105),
        run_case("real-lapse-fit-hessian", pcs, dict(lapse="fit", evidence="hessian"),
                 make_comparisons(pcs, 200, seed=6), REAL_CHECKPOINTS, pair_seed=106),
    ]
    write(Path(out), dict(source=str(voices), ids=list(pool.ids), pcs=pcs.tolist(), cases=cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--voices", help="real voices.json: write a real-pool reference to --out")
    parser.add_argument("--out", help="output path for --voices (outside the repo; never commit it)")
    args = parser.parse_args()
    if args.voices:
        if not args.out:
            parser.error("--voices needs --out")
        real(args.voices, args.out)
    else:
        synthetic()


if __name__ == "__main__":
    main()
