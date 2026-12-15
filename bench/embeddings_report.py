"""Tables for docs/research/embeddings-in-model.md from the four-input sweep.

Usage:
  python -m bench.embeddings_report RESULTS_DIR [...] --json out.json > out.md

Reads every *.jsonl under the given folders (bench/configs/embeddings-in-model.toml writes one
file per taste source and family). Rows without "taste_features" are acoustic tastes. Within a
taste source, each listener's accuracy divides its Spearman score by one shared ceiling over
the taste's own features (ceiling_taste; ceiling_raw for acoustic tastes, whose features are
the model pool's), so every variant has the same denominator. Families are averaged equally;
paired intervals resample listeners within families (bench.summarize).
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

from .listeners import HELDOUT_FAMILIES
from .results import listener_key, read_rows, resume_key
from .summarize import (cell, family_average, finite, group_by, paired_accuracy, paired_means,
                        per_family, score, variants)

REFERENCE = "mix-bald50-modes50-w40+ep-rawmix-lag18"
VARIANTS = {
    REFERENCE: "current (pc10+raw)",
    "mix-bald50-modes50-w40+ep-pc10mix-lag18": "pca (pc10)",
    "mix-bald50-modes50-w40+ep-embmix-lag18": "emb (ECAPA 1-10)",
    "mix-bald50-modes50-w40+ep-rawembmix-lag18": "pc10+raw+emb",
}
BLOCKS_VARIANT = "mix-bald50-modes50-w40+ep-rawembmix-lag18"
SOURCES = ("acoustic", "emb", "mixed")
TRIALS = (200, 400)
SHORTLISTS = (("plain", "top-10"), ("knn-20", "kNN-20"))


def load(folders):
    rows = {}
    for folder in folders:
        for path in sorted(Path(folder).rglob("*.jsonl")):
            for row in read_rows(path):
                source = row.get("taste_features", "acoustic")
                rows[(source, resume_key(row))] = row
    return rows.values()


def with_accuracy(rows):
    """Attach the shared taste-feature ceiling and accuracy to each row of one taste source."""
    caps = {}
    for row in rows:
        value = row.get("ceiling_taste", row.get("ceiling_raw"))
        if finite(value):
            caps[listener_key(row)] = value
    out = []
    for row in rows:
        cap = caps.get(listener_key(row))
        spearman = row.get("spearman")
        accuracy = (spearman / cap if row["family"] != "null" and finite(spearman)
                    and cap is not None and cap > 0 else None)
        out.append({**row, "accuracy": accuracy, "shortlists": variants(row), "ceiling_shared": cap})
    return out


def pairs_against(rows, reference_rows):
    baseline = {listener_key(row): row for row in reference_rows}
    return [(row, baseline[listener_key(row)]) for row in rows if listener_key(row) in baseline]


def real_value(name, metric):
    def value(row):
        return row["shortlists"].get(name, {}).get(metric) if row["family"] != "null" else None
    return value


def spearman_value(row):
    return row.get("spearman") if row["family"] != "null" else None


def overconfidence_value(row):
    return row.get("overconfidence") if row["family"] == "null" else None


def scores(rows):
    result = score(rows, include_composite=False)
    result["spearman"] = family_average(rows, spearman_value)
    result["sessions"] = len(rows)
    result["listeners_with_areas"] = sum(1 for row in rows
                                         if "mode_coverage" in row["shortlists"].get("knn-20", {}))
    return result


def differences(pairs):
    result = paired_accuracy(pairs)
    for key, metric in (("spearman", spearman_value), ("honesty", overconfidence_value)):
        if (diff := paired_means(pairs, metric)) is not None:
            result[key] = diff
    for name, _ in SHORTLISTS:
        for metric in ("mode_coverage", "shortlist_regret"):
            if (diff := paired_means(pairs, real_value(name, metric))) is not None:
                result[f"{name} {metric}"] = diff
    return result


def block_weights(rows):
    weights = [row["block_weights"] for row in rows if row.get("block_weights")]
    if not weights:
        return None
    w = np.array(weights)
    by_family = {family: float(np.mean([row["block_weights"][-1] for row in group]))
                 for family, group in sorted(group_by(rows, lambda row: row["family"]).items())
                 if all(row.get("block_weights") for row in group)}
    return {"mean": w.mean(axis=0).tolist(), "sd": w.std(axis=0).tolist(), "n": len(w),
            "last_below_0.1": float(np.mean(w[:, -1] < 0.1)),
            "last_median": float(np.median(w[:, -1])),
            "last_by_family": by_family}


def ceilings(rows):
    first = {}
    for row in rows:
        if row["strategy"] == REFERENCE and row["family"] != "null":
            first.setdefault(listener_key(row), row)
    out = {}
    for name in ("ceiling_shared", "ceiling_raw", "ceiling", "ceiling_emb"):
        values = defaultdict(list)
        for row in first.values():
            if finite(row.get(name)):
                values[row["family"]].append(row[name])
        out[name] = mean(mean(v) for v in values.values()) if values else None
    return out


def by_snr(rows, reference_rows):
    out = {}
    for snr, group in sorted(group_by(rows, lambda row: row["snr"]).items()):
        pairs = pairs_against(group, reference_rows)
        out[snr] = {"spearman": paired_means(pairs, spearman_value),
                    "knn-20 mode_coverage": paired_means(pairs, real_value("knn-20", "mode_coverage"))}
    return out


def report(rows):
    result = {}
    for (source, heldout), group in sorted(group_by(
            rows, lambda row: (row.get("taste_features", "acoustic"),
                               row["family"] in HELDOUT_FAMILIES)).items()):
        group = with_accuracy(group)
        part = result.setdefault(source, {}).setdefault("heldout" if heldout else "standard", {})
        part["ceilings"] = ceilings(group)
        for trial in TRIALS:
            at = [row for row in group if row["trial"] == trial]
            if not at:
                continue
            by_variant = group_by(at, lambda row: row["strategy"])
            reference = by_variant.get(REFERENCE, [])
            part[trial] = {
                "scores": {name: scores(by_variant[name]) for name in VARIANTS if name in by_variant},
                "differences": {name: differences(pairs_against(by_variant[name], reference))
                                for name in VARIANTS if name in by_variant and name != REFERENCE},
                "block_weights": {name: block_weights(by_variant[name])
                                  for name in (REFERENCE, BLOCKS_VARIANT) if name in by_variant},
                "by_snr": {name: by_snr(by_variant[name], reference)
                           for name in VARIANTS if name in by_variant and name != REFERENCE},
            }
    return result


def interval_cell(diff):
    if not diff:
        return ""
    return f"{diff['difference']:+.3f} [{diff['low']:+.3f}, {diff['high']:+.3f}]"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


def markdown(result):
    out = []
    for source in SOURCES:
        if source not in result:
            continue
        for slice_name in ("standard", "heldout"):
            part = result[source].get(slice_name)
            if not part:
                continue
            title = "held-out wild families" if slice_name == "heldout" else "standard families"
            caps = part["ceilings"]
            out.append(f"## {source} tastes, {title}\n")
            out.append("Mean ceilings (family-balanced, real families): taste features "
                       f"{cell(caps['ceiling_shared'])}, acoustic pc10+raw {cell(caps['ceiling_raw'])}, "
                       f"pc10 {cell(caps['ceiling'])}, ECAPA 1-10 {cell(caps['ceiling_emb'])}.\n")
            for trial in TRIALS:
                if trial not in part:
                    continue
                at = part[trial]
                rows = []
                for name, label in VARIANTS.items():
                    s = at["scores"].get(name)
                    if s is None:
                        continue
                    short = s["shortlists"]
                    rows.append([label, s["spearman"], s["accuracy"],
                                 short.get("plain", {}).get("mode_coverage"),
                                 short.get("knn-20", {}).get("mode_coverage"),
                                 short.get("knn-20", {}).get("shortlist_regret"),
                                 short.get("plain", {}).get("shortlist_regret"),
                                 f"{s['worst_family']} {cell(s['worst_family_accuracy'])}" if s["worst_family"] else "",
                                 s["honesty"], s["sessions"]])
                out.append(f"### {trial} comparisons\n")
                out.append(table(["Variant", "Spearman", "Accuracy", "Top-10 areas", "kNN-20 areas",
                                  "kNN-20 regret", "Top-10 regret", "Worst family", "Null overconf.",
                                  "Sessions"], rows) + "\n")
                diff_rows = []
                for name, label in VARIANTS.items():
                    d = at["differences"].get(name)
                    if not d:
                        continue
                    diff_rows.append([label, interval_cell(d.get("spearman")), interval_cell(d.get("accuracy")),
                                      interval_cell(d.get("plain mode_coverage")),
                                      interval_cell(d.get("knn-20 mode_coverage")),
                                      interval_cell(d.get("knn-20 shortlist_regret")),
                                      interval_cell(d.get("worst_family_accuracy")),
                                      interval_cell(d.get("honesty")),
                                      d.get("accuracy", {}).get("n")])
                out.append(f"Paired change vs current at {trial} [95% interval]:\n")
                out.append(table(["Variant", "Spearman", "Accuracy", "Top-10 areas", "kNN-20 areas",
                                  "kNN-20 regret", "Worst family", "Null overconf.", "Pairs"], diff_rows) + "\n")
                weights = at["block_weights"].get(BLOCKS_VARIANT)
                if weights:
                    pc, raw, emb = weights["mean"]
                    out.append(f"pc10+raw+emb block weights at {trial} (mean over {weights['n']} sessions): "
                               f"PC {pc:.3f}, raw {raw:.3f}, ECAPA {emb:.3f} "
                               f"(median ECAPA {weights['last_median']:.3f}; below 0.1 in "
                               f"{weights['last_below_0.1']:.0%}).\n")
                snr_rows = []
                for name, label in VARIANTS.items():
                    for snr, d in sorted(at["by_snr"].get(name, {}).items()):
                        snr_rows.append([label, snr, interval_cell(d["spearman"]),
                                         interval_cell(d["knn-20 mode_coverage"])])
                if snr_rows:
                    out.append(table(["Variant", "Choice SNR", "Spearman change", "kNN-20 areas change"],
                                     snr_rows) + "\n")
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    result = report(list(load(args.folders)))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1, default=float))
    print(markdown(result))


if __name__ == "__main__":
    main()
