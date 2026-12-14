"""The voice pool the benchmark runs on: what models see and what listeners may like.

Models see the 10 cleaned PCA components. Simulated listeners may also base their
taste on the 88 raw measurements, which the components only partly capture.
"""

import json
from dataclasses import dataclass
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


def load_pool(path=None):
    if path is None:
        path = voice_path()
    data = json.loads(Path(path).read_text())
    axes = data["axes"]
    pc_index = [i for i, axis in enumerate(axes) if axis["group"] == "PCA"]
    raw_index = [i for i, axis in enumerate(axes) if axis["group"] == "Measurements"]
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
    return Pool(ids, pcs, raw, [axes[i]["label"] for i in raw_index], residual)
