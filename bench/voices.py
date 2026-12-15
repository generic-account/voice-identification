"""The voice pool the benchmark runs on: what models see and what listeners may like.

Models see the 10 cleaned PCA components. Simulated listeners may also base their
taste on the 88 raw measurements, which the components only partly capture.

`load_pool(path, embedding="ECAPA")` also reads a speaker-embedding block (all of
that embedding's components, in component order) from a catalog made by
scripts/add_embedding_axes.py. Without `embedding` the pool is exactly what it was
before embeddings existed, whatever the catalog holds.

`taste_pool(pool, features)` builds the catalog a simulated listener's taste is drawn
from (see TASTE_FEATURES). It keeps the Pool shape, so every taste family works
unchanged on embedding features.
"""

import json
from dataclasses import dataclass, replace
from os import environ
from pathlib import Path
from statistics import NormalDist

import numpy as np

VOICES = Path("data/explorer/voices.json")


@dataclass(frozen=True)
class Pool:
    ids: list          # speaker IDs
    pcs: np.ndarray    # n x 10 component scores, as the explorer shows them
    raw: np.ndarray    # n x 88 measurements, rank-normalized to unit normal scores
    raw_names: list
    residual: np.ndarray  # raw, minus what the 10 components explain (column-standardized)
    emb: np.ndarray = None    # n x k speaker-embedding components, if loaded (load_pool embedding=)
    emb_names: list = None
    common: np.ndarray = None  # the "shared" family's common taste, if not pitch and formants


TASTE_FEATURES = ("acoustic", "emb", "mixed")
MIXED_PCS = 5        # mixed tastes: PCA 1..5 plus embedding 1..5 in place of the 10 PCs
TASTE_EMB_RAW = 20   # embedding components that stand in for (or join) the measurements
EXPLAINED = 1e-10    # residual variance share below which a column counts as fully explained

def normal_scores(column):
    order = np.argsort(np.argsort(column, kind="stable"), kind="stable")
    quantiles = (order + 0.5) / len(column)
    inverse = np.vectorize(NormalDist().inv_cdf)
    return inverse(quantiles)


def standardize(matrix):
    matrix = matrix - matrix.mean(axis=0)
    spread = matrix.std(axis=0)
    spread[spread == 0] = 1
    return matrix / spread


def voice_path():
    if "BENCH_VOICES" in environ:
        return Path(environ["BENCH_VOICES"])
    if "BURST_DATA" in environ:
        path = Path(environ["BURST_DATA"]) / "voices" / "voices.json"
        if path.is_file():
            return path
    return VOICES


def load_pool(path=None, *, embedding=None):
    """Read a catalog. `embedding` (e.g. "ECAPA") adds that embedding's axes as pool.emb."""
    if path is None:
        path = voice_path()
    data = json.loads(Path(path).read_text())
    axes = data["axes"]
    pc_index = [i for i, axis in enumerate(axes) if axis["group"] == "PCA"]
    raw_index = [i for i, axis in enumerate(axes) if axis["group"] == "Measurements"]
    emb_index = []
    if embedding is not None:
        emb_index = sorted((i for i, axis in enumerate(axes) if axis.get("embedding") == embedding),
                           key=lambda i: axes[i]["component"])
        if not emb_index:
            raise ValueError(f"{path} has no {embedding!r} embedding axes")
    ids, rows = [], []
    for voice in data["voices"]:
        values = voice["values"].get("grandfather") or voice["values"].get("rainbow")
        if values is None or any(value is None for value in values):
            continue
        ids.append(voice["id"])
        rows.append(values)
    table = np.asarray(rows, dtype=float)
    pcs = table[:, pc_index]
    raw = standardize(np.column_stack([normal_scores(table[:, i]) for i in raw_index]))
    # Least squares of each measurement on the components; what is left is invisible to models.
    design = np.column_stack([np.ones(len(pcs)), pcs])
    coefficients, *_ = np.linalg.lstsq(design, raw, rcond=None)
    residual = standardize(raw - design @ coefficients)
    pool = Pool(ids, pcs, raw, [axes[i]["label"] for i in raw_index], residual)
    if emb_index:
        pool = replace(pool, emb=table[:, emb_index], emb_names=[axes[i]["label"] for i in emb_index])
    return pool


def residual_block(raw, pcs):
    """Standardized part of each raw column the pcs do not explain linearly.

    A column the pcs reproduce (an embedding component that is also a pc) becomes
    exactly zero rather than standardized rounding noise.
    """
    design = np.column_stack([np.ones(len(pcs)), pcs])
    coefficients, *_ = np.linalg.lstsq(design, raw, rcond=None)
    left = raw - design @ coefficients
    explained = left.var(axis=0) <= EXPLAINED * raw.var(axis=0)
    left[:, explained] = 0
    return standardize(left)


def taste_pool(pool, features="acoustic"):
    """The features a simulated listener's taste is drawn from.

    acoustic: the pool itself (PCA scores and measurements).
    emb:      embedding components 1..10 in place of the PCs and 1..20 in place of the
              measurements; the residual is what components 1..10 miss (11..20). The
              shared family's common taste (pitch and formants) is replaced by its
              least-squares projection on components 1..20.
    mixed:    PCA 1..5 plus embedding 1..5 in place of the PCs, the embedding half scaled
              to the PCA half's total variance; the measurements plus embedding 1..20
              in place of the measurements. The shared family keeps pitch and formants.
    """
    if features == "acoustic":
        return pool
    if features not in TASTE_FEATURES:
        raise ValueError(f"taste features must be one of {', '.join(TASTE_FEATURES)}, not {features!r}")
    if pool.emb is None:
        raise ValueError(f"{features} tastes need an embedding block: load_pool(..., embedding=...)")
    count = min(TASTE_EMB_RAW, pool.emb.shape[1])
    emb = standardize(pool.emb[:, :count])
    names = pool.emb_names[:count]
    if features == "emb":
        pcs = emb[:, :min(10, count)]
        raw, raw_names = emb, list(names)
        common = None
        if "Pitch, mean (Hz)" in pool.raw_names:
            acoustic = pool.raw[:, [pool.raw_names.index(name) for name in
                                    ("Pitch, mean (Hz)", "F1, mean (Hz)", "F2, mean (Hz)", "F3, mean (Hz)")]]
            target = acoustic.sum(axis=1)
            design = np.column_stack([np.ones(len(emb)), emb])
            coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
            common = standardize((design @ coefficients)[:, None])[:, 0]
    else:
        acoustic = pool.pcs[:, :MIXED_PCS]
        embedded = emb[:, :MIXED_PCS]
        embedded = embedded * np.sqrt(acoustic.var(axis=0).sum() / embedded.var(axis=0).sum())
        pcs = np.column_stack([acoustic, embedded])
        raw = np.column_stack([pool.raw, emb])
        raw_names = [*pool.raw_names, *names]
        common = None
    return replace(pool, pcs=pcs, raw=raw, raw_names=raw_names, residual=residual_block(raw, pcs),
                   common=common)
