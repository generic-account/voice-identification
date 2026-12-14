"""Write Python reference outputs for the browser pair rules and shortlists (web/acquire.mjs,
web/shortlist.mjs).

Default: synthetic pools only (40 voices, and the 857-voice "shaped" pool of export_parity),
written to tests/fixtures/rules-parity-*.json (committed; no data/ content):

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m bench.export_rules_parity

Real pool (never commit the output; keep it in a scratch folder):

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m bench.export_rules_parity \
        --voices data/explorer/voices.json --out "$TMPDIR/rules-parity-real.json"
    node scripts/check_rules_parity.mjs data/explorer/voices.json "$TMPDIR/rules-parity-real.json"

Model states come from short simulated sessions run by each finalist strategy, replayed to
checkpoints, plus a crafted state where one voice wins everything (it exhausts the maxvar pool
and makes Thompson challengers fall back). For each state the file holds the posterior
factors (so the browser can score the very same posterior), BALD and maxvar pair scores, the
rule choices given recorded randomness, full next-pair calls of the three finalists with the
uniforms and draws they consumed, one Matheron draw with its normals, and the shortlists.

No Python behaviour changes: randomness is recorded by wrapping the numpy Generator, and rule
calls by subclassing Selector (TracingSelector); both delegate to the unchanged code.
"""

import argparse
import base64
import json
from dataclasses import asdict
from math import ceil
from pathlib import Path

import numpy as np

from bench import run
from bench.export_parity import shaped_pool, small_pool
from bench.model import Kernels, Model
from bench.strategies import RETRIES, Selector, bald, bald_bound, load_strategies
from bench.voices import load_pool

FIXTURES = Path("tests/fixtures")
CONFIG = Path("bench/configs/round2-tune4-upgrades.json")
FINALISTS = ("mv-f0.3-b2+ep", "mix-bald50-modes50-w40+ep", "tt-b0.5-e0.15-cov+ep")
SHORTLISTS = ("plain", "spacing-0.6", "knn-10", "knn-20")
MAXVAR_SETTINGS = ((0.3, 2.0), (0.05, 0.0), (1.0, 2.0))
TOP_TWO_BETAS = (0.5, 0.0, 1.0)
SAMPLE_PAIRS = 200


def b64(values):
    """Little-endian float64 bytes, base64: exact and about half the size of JSON numbers."""
    return base64.b64encode(np.ascontiguousarray(values, dtype="<f8").tobytes()).decode()


class RecordingRng:
    """A numpy Generator that logs the uniforms it hands out, in order.

    Every call is delegated to the wrapped generator, so the stream is unchanged. choice with
    probabilities consumes one uniform (checked against a copy of the generator state);
    choice without them (random_pair) is logged as an opaque event the browser cannot replay.
    """

    def __init__(self, rng):
        self.rng = rng
        self.uniforms = []
        self.choices = []
        self.normals = []

    def random(self, size=None):
        value = self.rng.random(size)
        self.uniforms.extend(np.atleast_1d(value).tolist())
        return value

    def choice(self, a, size=None, replace=True, p=None):
        if p is None:
            value = self.rng.choice(a, size=size, replace=replace)
            self.choices.append(np.asarray(value).tolist())
            return value
        state = self.rng.bit_generator.state
        value = self.rng.choice(a, size=size, replace=replace, p=p)
        twin = np.random.Generator(type(self.rng.bit_generator)())
        twin.bit_generator.state = state
        u = twin.random()
        cdf = np.cumsum(p)
        cdf /= cdf[-1]
        if twin.bit_generator.state != self.rng.bit_generator.state or \
                np.asarray(a)[int(np.searchsorted(cdf, u, side="right"))] != value or size is not None:
            raise RuntimeError("Generator.choice with p no longer consumes exactly one uniform")
        self.uniforms.append(float(u))
        return value

    def normal(self, size=None):
        value = self.rng.normal(size=size)
        self.normals.append(np.atleast_1d(value).copy())
        return value

    def permutation(self, *args, **kwargs):
        raise NotImplementedError("not used by the ported rules")


def _traced(name, method):
    def run_rule(self, *args, **kwargs):
        self.trace.append(name)
        return method(self, *args, **kwargs)
    return run_rule


class TracingSelector(Selector):
    """Selector that logs which rules ran and every posterior draw, then defers to Selector.

    With `winners`, `draws` returns one-hot rows for those voices instead of sampling (only
    their argmax matters to modes), to build modes cases with chosen winners.
    """

    RULE_METHODS = {rule: _traced(rule, method) for rule, method in Selector.RULE_METHODS.items()}

    def __init__(self, *args, winners=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace, self.drawn, self.full = [], [], set()
        self.winners = winners

    def draw(self, model, temperature=1.0):
        f = super().draw(model, temperature)
        self.drawn.append(np.array(f))
        return f

    def draws(self, model, count, temperature=1.0):
        if self.winners is None:
            return super().draws(model, count, temperature)
        rows = np.zeros((len(self.winners), self.n))
        rows[np.arange(len(self.winners)), self.winners] = 1.0
        return rows

    def challenger(self, model, leader, temperature, exclude=(), unasked=True):
        before = len(self.drawn)
        voice = super().challenger(model, leader, temperature, exclude, unasked)
        if len(self.drawn) - before == RETRIES:
            self.full.add(len(self.drawn) - 1)   # the fallback reads this whole draw
        return voice

    def random_pair(self):
        self.trace.append("random")
        return super().random_pair()

    def coverage_pair(self):
        self.trace.append("coverage")
        return super().coverage_pair()

    def best_pair(self, posterior, rule, top=None):
        self.trace.append(rule)
        return super().best_pair(posterior, rule, top)

    def ucb_pair(self, model, beta):
        self.trace.append("ucb")
        return super().ucb_pair(model, beta)

    def outside_pair(self, model, reps, reach, beta):
        self.trace.append("outside")
        return super().outside_pair(model, reps, reach, beta)


def taste_values(pcs):
    """A taste with a slope and two liked areas, so modes finds more than one."""
    z = (pcs - pcs.mean(axis=0)) / pcs.std(axis=0)
    bump = np.exp(-0.5 * ((z[:, 1] - 0.8) ** 2 + z[:, 3] ** 2))
    other = np.exp(-0.5 * ((z[:, 1] + 1.0) ** 2 + (z[:, 4] - 0.5) ** 2))
    return 0.6 * z[:, 0] - 0.4 * z[:, 2] + 1.8 * bump + 1.5 * other


def simulate(pcs, strategy, budget, seed):
    """Comparisons from a session where `strategy` picks pairs and taste_values answers."""
    n = len(pcs)
    model = Model(Kernels(pcs), "gp", **strategy.model_options)
    selector = Selector(strategy, n, np.random.default_rng([seed, 1]), points=pcs)
    answers = np.random.default_rng([seed, 2])
    taste = taste_values(pcs)
    comparisons = []
    for trial in range(budget):
        i, j = selector.next_pair(model, trial)
        selector.record(i, j)
        chose = bool(taste[i] - taste[j] + answers.normal() > 0)
        model.add(i, j, chose)
        comparisons.append([int(i), int(j), chose])
    return comparisons


def replay(kernels, options, comparisons):
    model = Model(kernels, "gp", **options)
    for comparison in comparisons:
        model.add(*comparison)
    return model


def selector_for(strategy, n, pcs, history, seed, **kwargs):
    rng = RecordingRng(np.random.default_rng(seed))
    selector = TracingSelector(strategy, n, rng, points=pcs, **kwargs)
    for i, j in history:
        selector.record(i, j)
    return selector, rng


def direct(selector, model):
    """Set the per-pick caches next_pair sets, before calling a rule method directly."""
    selector._model, selector._root, selector._covariance = model, None, None
    return selector


def draws_payload(selector, compact):
    """Each draw in full, or (compact) as its top 16 voices unless a fallback read all of it."""
    out = []
    for k, f in enumerate(selector.drawn):
        if compact and k not in selector.full:
            top = np.argsort(-f, kind="stable")[:16]
            out.append({"top": top.tolist(), "values": f[top].tolist()})
        else:
            out.append({"full": b64(f)})
    return out


def call_payload(selector, rng, pair, compact, winners_only=False):
    payload = dict(trace=list(selector.trace), uniforms=rng.uniforms, opaque=len(rng.choices),
                   pair=None if pair is None else [int(v) for v in pair])
    if winners_only:
        payload["winners"] = [int(np.argmax(f)) for f in selector.drawn]
    else:
        payload["draws"] = draws_payload(selector, compact)
    return payload


def state_payload(label, pcs, kernels, strategies, options, comparisons, seed, calls):
    n = len(pcs)
    compact = n > 100
    model = replay(kernels, options, comparisons)
    post = model.posterior
    history = [(i, j) for i, j, _ in comparisons]
    T = len(history)
    probe, _ = selector_for(strategies[FINALISTS[0]], n, pcs, history, [seed, 0])
    asked = probe.asked
    rng = np.random.default_rng([seed, 99])

    covariance = post.covariance()
    d = np.diag(covariance)
    iu, ju = probe.pair_i, probe.pair_j
    var = np.maximum((d[:, None] + d[None, :] - 2 * covariance).take(probe.flat), 1e-12)
    lapse = post.lapse
    score = bald(post.mean[iu] - post.mean[ju], var, lapse)
    score[asked] = -np.inf
    order = np.argsort(-score, kind="stable")
    unasked = np.flatnonzero(~asked)
    sample = np.unique(np.concatenate([order[:5], rng.choice(unasked, min(SAMPLE_PAIRS, len(unasked)),
                                                              replace=False)]))
    selector, srng = selector_for(strategies[FINALISTS[0]], n, pcs, history, [seed, 1])
    chosen = direct(selector, model).best_pair(post, "bald")
    bald_case = dict(
        pairs=[[int(iu[k]), int(ju[k])] for k in sample], variance=var[sample].tolist(),
        bound=bald_bound(var[sample], lapse).tolist(), score=score[sample].tolist(),
        best=[int(iu[order[0]]), int(ju[order[0]])], best_score=float(score[order[0]]),
        runner_up_score=float(score[order[1]]), call=call_payload(selector, srng, chosen, compact))

    maxvar_cases = []
    for top_fraction, beta in MAXVAR_SETTINGS:
        if top_fraction < 1:
            ucb = post.mean + beta * np.sqrt(np.maximum(d, 0))
            pool = np.sort(np.argsort(-ucb, kind="stable")[:max(2, ceil(top_fraction * n))])
        else:
            pool = np.arange(n)
        a, b = np.triu_indices(len(pool), 1)
        a, b = pool[a], pool[b]
        pool_var = d[a] + d[b] - 2 * covariance[a, b]
        pool_var[asked[probe.pair_indices(a, b)]] = -np.inf
        ranked = np.sort(pool_var)[::-1]
        pick = rng.choice(len(a), min(100, len(a)), replace=False)
        selector, srng = selector_for(strategies[FINALISTS[0]], n, pcs, history, [seed, 2])
        pair = direct(selector, model).maxvar_pair(model, top_fraction=top_fraction, beta=beta)
        maxvar_cases.append(dict(
            top_fraction=top_fraction, beta=beta, pool=pool.tolist(),
            pairs=[[int(a[k]), int(b[k])] for k in pick], variance=b64(pool_var[pick]),
            margin=float(ranked[0] - ranked[1]) if len(ranked) > 1 and np.isfinite(ranked[1]) else None,
            call=call_payload(selector, srng, pair, compact)))

    leader = int(np.argmax(post.mean))
    difference = direct(probe, model).difference_ucb(post, leader, 2.0, probe.partners(leader))
    selector, srng = selector_for(strategies[FINALISTS[0]], n, pcs, history, [seed, 3])
    ucb = dict(beta=2.0, leader=leader, difference=b64(difference),
               call=call_payload(selector, srng, direct(selector, model).ucb_pair(model, 2.0), compact))

    knobs = probe.knobs["modes"]
    top = np.argsort(-post.mean, kind="stable")
    crafted = [None, [int(top[0])] * knobs["draws"], [int(v) for v in np.resize(top[:8], knobs["draws"])],
               [int(v) for v in rng.choice(top[:30], knobs["draws"])]]
    modes_cases = []
    for k, winners in enumerate(crafted):
        selector, srng = selector_for(strategies[FINALISTS[1]], n, pcs, history, [seed, 4, k], winners=winners)
        pair = direct(selector, model).modes_pair(model, **knobs)
        case = call_payload(selector, srng, pair, compact, winners_only=True)
        if winners is not None:
            case["winners"] = winners
        _, median = selector.distance()
        reps, _, mass, _ = selector.areas(np.array(case["winners"]), post.mean, knobs["radius"] * median)
        modes_cases.append(dict(knobs=knobs, reps=reps, mass=mass, **case))

    top_two_cases = []
    for k, beta in enumerate(TOP_TWO_BETAS):
        selector, srng = selector_for(strategies[FINALISTS[2]], n, pcs, history, [seed, 5, k])
        pair = direct(selector, model).top_two_pair(model, beta=beta, temperature=1.0)
        top_two_cases.append(dict(beta=beta, temperature=1.0, **call_payload(selector, srng, pair, compact)))

    selector, srng = selector_for(strategies[FINALISTS[2]], n, pcs, history, [seed, 6])
    coverage = call_payload(selector, srng, direct(selector, model).coverage_pair(), compact)

    next_pairs = []
    for name in FINALISTS:
        for k in range(calls):
            selector, srng = selector_for(strategies[name], n, pcs, history, [seed, 7, k])
            pair = selector.next_pair(model, T)
            winners_only = bool(selector.trace) and selector.trace[0] == "modes"
            next_pairs.append(dict(strategy=name, seed=k, trial=T,
                                   **call_payload(selector, srng, pair, compact, winners_only)))

    normal_rng = RecordingRng(np.random.default_rng([seed, 8]))
    f = post.sample(normal_rng, model.prior_root())
    z0 = normal_rng.normals[0]
    z = normal_rng.normals[1] if len(normal_rng.normals) > 1 else np.zeros(0)
    sample_case = dict(z0=b64(z0), z=b64(z), f=b64(f))

    distance, neighbors = run.shortlist_geometry(pcs)
    run._state.update(distance=distance, neighbors=neighbors, kernels=kernels)
    variants = run.shortlist_variants(model, np.random.default_rng(0))
    shortlists = {name: [int(v) for v in variants[name]] for name in SHORTLISTS}

    sub = np.array(sorted({0, 3, 7, 11, 19, n - 1, leader}))
    return dict(
        label=label, T=T, comparisons=comparisons, hyper=dict(model.hyper), lapse=float(lapse),
        mean=b64(post.mean), root=b64(post.root), L=b64(post.L[np.tril_indices(T)]), a=b64(post.a),
        mean_ties=bool(len(np.unique(post.mean)) < n),
        covariance=dict(voices=sub.tolist(), block=b64(covariance[np.ix_(sub, sub)]), diag=b64(d)),
        selector_median=float(probe.distance()[1]), kernel_median=float(kernels.median_distance),
        bald=bald_case, maxvar=maxvar_cases, ucb=ucb, modes=modes_cases, top_two=top_two_cases,
        coverage=coverage, next_pair=next_pairs, sample=sample_case, shortlists=shortlists)


def dominant_comparisons(n, leader=0):
    """The leader beats every other voice: it has no partner left, and draws all pick it."""
    return [[leader, j, True] for j in range(n) if j != leader]


def build(pcs, checkpoints, budget, calls, seed, dominant):
    strategies = load_strategies(CONFIG)
    options = strategies[FINALISTS[0]].model_options
    if any(strategies[name].model_options != options for name in FINALISTS):
        raise RuntimeError("the finalists no longer share one model")
    kernels = Kernels(pcs)
    states = [state_payload("prior", pcs, kernels, strategies, options, [], seed, calls)]
    for k, name in enumerate(FINALISTS):
        comparisons = simulate(pcs, strategies[name], budget, seed + k)
        for T in checkpoints:
            states.append(state_payload(f"{name} T={T}", pcs, kernels, strategies, options,
                                        comparisons[:T], seed + 10 * (k + 1) + T, calls))
            print(f"  {name} T={T}", flush=True)
    if dominant:
        states.append(state_payload("dominant", pcs, kernels, strategies, options,
                                    dominant_comparisons(len(pcs)), seed + 500, calls))
    check_coverage(states, dominant)
    return dict(pcs=pcs.tolist(), model_options=options,
                strategies={name: asdict(strategies[name]) for name in FINALISTS}, states=states)


def check_coverage(states, dominant):
    """Fail if the fixture misses a branch the browser port must reproduce."""
    seen = set()
    for state in states:
        for call in state["next_pair"]:
            seen.add((call["strategy"], call["trace"][0]))
            seen.add(("trace", "/".join(call["trace"])))
        for case in state["modes"]:
            seen.add(("modes call", "/".join(case["trace"])))   # direct: no "modes" entry
        for case in state["top_two"]:
            seen.add(("trace", "/".join(case["trace"])))
        for case in state["maxvar"]:
            seen.add(("maxvar call", "/".join(case["call"]["trace"])))   # direct: no "maxvar" entry
    needed = {(FINALISTS[0], "maxvar"), (FINALISTS[0], "random"), (FINALISTS[1], "bald"),
              (FINALISTS[1], "modes"), (FINALISTS[1], "random"), (FINALISTS[2], "top-two-thompson"),
              (FINALISTS[2], "coverage"), ("modes call", ""), ("modes call", "outside")}
    if dominant:
        needed.add(("maxvar call", "ucb"))
    if missing := needed - seen:
        raise RuntimeError(f"fixture misses branches {sorted(missing)}; change the seeds")


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(f"wrote {path} ({path.stat().st_size // 1024} KB)")


def synthetic():
    small = small_pool()
    write(FIXTURES / "rules-parity-small.json", dict(
        source="bench/export_rules_parity.py", **build(small, (7, 30, 41, 64), 64, calls=6, seed=40, dominant=True)))
    shaped = shaped_pool()
    write(FIXTURES / "rules-parity-shaped.json", dict(
        source="bench/export_rules_parity.py", **build(shaped, (41, 60), 60, calls=4, seed=857, dominant=False)))


def real(voices, out):
    pool = load_pool(voices)
    write(Path(out), dict(source=str(voices), ids=list(pool.ids),
                          **build(pool.pcs, (50, 200), 200, calls=4, seed=2026, dominant=False)))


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
