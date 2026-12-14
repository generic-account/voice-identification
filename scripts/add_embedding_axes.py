"""Add speaker-embedding axes to the explorer data, written to a separate file.

Reads the explorer's voices.json and the recording-cleaned embeddings from
scripts/analyze_embeddings.py (standardized PCs, one row per voice, in voices.json order) and
appends every component as an axis in its own group. Each voice gets the same embedding values
for every passage it has: the embeddings pool both readings. Everything else is left as it was,
so the PCA and measurement pools that bench/voices.py and web/voices-model.mjs read are unchanged.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

# (file stem, axis ID prefix, short name, axis group)
EMBEDDINGS = (
    ("ecapa", "ecapa", "ECAPA", "Voice embedding (ECAPA)"),
    ("wavlm-base-plus-sv", "wavlm-sv", "WavLM speaker", "Voice embedding (WavLM speaker)"),
)


def rounded(value):
    # Four significant digits, as clac_explorer_data.py writes the other axes.
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("embedding values must be finite")
    return float(f"{value:.4g}")


def add_embedding_axes(data, embeddings):
    """Return a copy of `data` with embedding axes appended.

    `embeddings` is a list of (key, name, group, method, voice_ids, matrix). Every voice in `data`
    must have an embedding row: a missing value would drop the voice from the model pools.
    """
    result = json.loads(json.dumps(data))
    groups = {axis["group"] for axis in result["axes"]}
    for key, name, group, method, voice_ids, matrix in embeddings:
        if group in groups:
            raise ValueError(f"{group} is already in the explorer data")
        groups.add(group)
        matrix = np.asarray(matrix, dtype=float)
        rows = {str(voice): i for i, voice in enumerate(voice_ids)}
        missing = [voice["id"] for voice in result["voices"] if voice["id"] not in rows]
        if missing:
            raise ValueError(f"{name} has no embedding for {len(missing)} voices, e.g. {missing[0]}")
        for component in range(1, matrix.shape[1] + 1):
            result["axes"].append({
                "id": f"emb:{key}:{component}", "group": group, "label": f"{name} {component}",
                "title": f"{name} embedding, component {component}", "embedding": name,
                "component": component, "method": method,
            })
        for voice in result["voices"]:
            values = [rounded(v) for v in matrix[rows[voice["id"]]]]
            for passage, row in voice["values"].items():
                if row:
                    row.extend(values)
    return result


def load_embeddings(folder, components=None, method="nap"):
    # NAP leaks less recording signal than the regression residual on every descriptor in the
    # tuned probes (docs/research/embeddings.md); the residual even raises sample-rate leakage.
    loaded = []
    for stem, key, name, group in EMBEDDINGS:
        with np.load(folder / f"{stem}-cleaned.npz") as archive:
            matrix = archive["nap"] if method == "nap" else archive["embeddings"]
            if components is not None:
                matrix = matrix[:, :components]
            label = f"nap-{int(archive['nap_k'])}" if method == "nap" else str(archive["method"])
            loaded.append((key, name, group, label, archive["voice_ids"], matrix))
    return loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voices", type=Path, default=Path("data/explorer/voices.json"))
    parser.add_argument("--embeddings", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--output", type=Path, default=Path("data/explorer/voices-emb.json"))
    parser.add_argument("--components", type=int, help="keep only the first N components")
    parser.add_argument("--method", choices=("nap", "residual"), default="nap",
                        help="which recording cleaning to use (default: nap)")
    args = parser.parse_args()
    if args.output.resolve() == args.voices.resolve():
        parser.error("write to a new file; voices.json stays as it is")
    data = json.loads(args.voices.read_text(encoding="utf-8"))
    result = add_embedding_axes(data, load_embeddings(args.embeddings, args.components, args.method))
    staging = args.output.with_suffix(".json.part")
    staging.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    staging.replace(args.output)
    added = len(result["axes"]) - len(data["axes"])
    print(f"{len(result['voices'])} voices, {added} embedding axes -> {args.output} "
          f"({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
