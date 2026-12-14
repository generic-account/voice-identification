"""Report family-balanced scores and paired listener differences across result files."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .results import SEED_SETS, listener_key, read_rows, resume_key

BOOTSTRAPS = 2000
TUNING_TRIALS = (100, 200)
LEGACY_SPACING = "spacing-0.4"


def finite(value):
    return value is not None and math.isfinite(value)


def average(values):
    values = [value for value in values if finite(value)]
    return mean(values) if values else None


def group_by(items, key):
    groups = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    return groups


def variants(row):
    if "shortlists" in row:
        return row["shortlists"]
    # Archived pilots stored just the original spacing metrics and plain coverage.
    return {
        LEGACY_SPACING: {name: row.get(name) for name in ("mode_coverage", "shortlist_regret")},
        "plain": {"mode_coverage": row.get("mode_coverage_plain")},
    }


def accuracy_rows(rows):
    """Resolve pilot ceilings from the random baseline even when it is filtered out."""
    ceilings = {}
    for row in rows:
        for name in ("ceiling", "ceiling_pcs"):
            value = row.get(name)
            if finite(value):
                key = listener_key(row)
                ceilings[key] = max(value, ceilings.get(key, -math.inf))
    for row in rows:
        cap = ceilings.get(listener_key(row))
        spearman = row.get("spearman")
        value = spearman / cap if row["family"] != "null" and finite(spearman) and cap else None
        yield {**row, "accuracy": value, "shortlists": variants(row), "ceiling_pc": cap}


def per_family(rows):
    scores = {family: average(row["accuracy"] for row in group)
              for family, group in sorted(group_by(rows, lambda row: row["family"]).items())}
    return {family: value for family, value in scores.items() if value is not None}


def score(rows):
    family_scores = per_family(rows)
    accuracy = average(family_scores.values())
    worst = min(family_scores, key=family_scores.get, default=None)
    worst_score = family_scores.get(worst)
    honesty = average(row.get("overconfidence") for row in rows if row["family"] == "null")
    shortlists = {}
    for name in dict.fromkeys(name for row in rows for name in row["shortlists"]):
        metrics = [row["shortlists"].get(name, {}) for row in rows if row["family"] != "null"]
        coverage = average(values.get("mode_coverage") for values in metrics)
        regret = average(values.get("shortlist_regret") for values in metrics)
        terms = (accuracy, worst_score, coverage, None if regret is None else 1 - regret)
        shortlists[name] = {
            "mode_coverage": coverage,
            "shortlist_regret": regret,
            "composite": mean(terms) if all(value is not None for value in terms) else None,
        }
    return {"accuracy": accuracy, "worst_family": worst, "worst_family_accuracy": worst_score,
            "honesty": honesty, "per_family": family_scores, "shortlists": shortlists}


def interval(point, samples, count):
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"difference": float(point), "low": float(low), "high": float(high), "n": count}


def paired_means(pairs, metric):
    differences = []
    for candidate, reference in pairs:
        a, b = metric(candidate), metric(reference)
        if finite(a) and finite(b):
            differences.append(a - b)
    if not differences:
        return None
    values = np.array(differences)
    rng = np.random.default_rng(0)
    samples = rng.choice(values, size=(BOOTSTRAPS, len(values)), replace=True)
    return interval(values.mean(), samples.mean(axis=1), len(values))


def paired_accuracy(pairs):
    """Resample matched listeners within each family, preserving equal family weights."""
    groups = defaultdict(list)
    for a, b in pairs:
        if finite(a["accuracy"]) and finite(b["accuracy"]):
            groups[a["family"]].append((a["accuracy"], b["accuracy"]))
    if not groups:
        return {}
    rng = np.random.default_rng(0)
    points, samples = [], []
    count = 0
    for values in groups.values():
        values = np.array(values)
        count += len(values)
        points.append(values.mean(axis=0))
        indexes = rng.integers(len(values), size=(BOOTSTRAPS, len(values)))
        samples.append(values[indexes].mean(axis=1))
    acc = np.mean(points, axis=0)
    worst = np.min(points, axis=0)
    acc_samples = np.mean(samples, axis=0)
    worst_samples = np.min(samples, axis=0)
    return {"accuracy": interval(acc[0] - acc[1], acc_samples[:, 0] - acc_samples[:, 1], count),
            "worst_family_accuracy": interval(worst[0] - worst[1], worst_samples[:, 0] - worst_samples[:, 1], count)}


def paired_differences(rows, reference):
    baseline = {listener_key(row): row for row in reference}
    pairs = []
    for row in rows:
        other = baseline.get(listener_key(row))
        if other is not None and (row.get("budget") == other.get("budget")
                                  or None in (row.get("budget"), other.get("budget"))):
            pairs.append((row, other))

    result = paired_accuracy(pairs)
    honesty = paired_means(pairs, lambda row: row.get("overconfidence") if row["family"] == "null" else None)
    if honesty is not None:
        result["honesty"] = honesty
    for name in dict.fromkeys(name for row in rows for name in row["shortlists"]):
        for metric in ("mode_coverage", "shortlist_regret"):
            def value(row):
                return row["shortlists"].get(name, {}).get(metric) if row["family"] != "null" else None

            diff = paired_means(pairs, value)
            if diff is not None:
                result[f"{name} {metric}"] = diff
    return result


def check_sessions(rows):
    """A displayed strategy name must identify one config and one row per listener/checkpoint."""
    configs, seen = {}, set()
    for row in rows:
        name = row["strategy"]
        if "strategy_config" in row:
            config = row["strategy_config"]
            if configs.setdefault(name, config) != config:
                raise ValueError(f"{name!r} identifies multiple configs in one seed set")
        key = (*listener_key(row), name, row["trial"])
        if key in seen:
            raise ValueError(f"multiple results for {key}; use files with one session budget")
        seen.add(key)


def summarize(rows, strategies=None, reference="random"):
    unique = {resume_key(row): row for row in rows}
    groups = group_by(accuracy_rows(unique.values()), lambda row: row.get("seed_set", "pilot"))
    report, display = {}, {}
    for seed_set, group in sorted(groups.items()):
        visible = [row for row in group if strategies is None or row["strategy"] in strategies]
        if not visible:
            continue
        names = {row["strategy"] for row in visible} | {reference}
        check_sessions([row for row in group if row["strategy"] in names])
        display[seed_set] = visible
        baseline = group_by((row for row in group if row["strategy"] == reference), lambda row: row["trial"])
        checkpoints = {}
        for trial, checkpoint in sorted(group_by(visible, lambda row: row["trial"]).items()):
            by_strategy = group_by(checkpoint, lambda row: row["strategy"])
            checkpoints[trial] = {
                "strategies": {name: score(items) for name, items in sorted(by_strategy.items())},
                "paired_differences": {name: diffs for name, items in sorted(by_strategy.items())
                                       if name != reference and (diffs := paired_differences(items, baseline[trial]))},
            }

        composite = {}
        if all(trial in checkpoints for trial in TUNING_TRIALS):
            first, last = (checkpoints[trial]["strategies"] for trial in TUNING_TRIALS)
            for name in sorted(first.keys() & last.keys()):
                a, b = first[name]["shortlists"], last[name]["shortlists"]
                scores = {}
                for variant in sorted(a.keys() & b.keys()):
                    x, y = a[variant]["composite"], b[variant]["composite"]
                    if x is not None and y is not None:
                        scores[variant] = mean((x, y))
                if scores:
                    composite[name] = scores
        report[seed_set] = {"reference": reference, "checkpoints": checkpoints, "tuning_composite": composite}
    return report, display


def cell(value):
    if value is None or isinstance(value, float) and not finite(value):
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value).replace("|", r"\|")


def table(heading, columns, rows):
    headers = [heading, *columns]
    lines = ["| " + " | ".join(map(cell, headers)) + " |", "|" + "---|" * len(headers)]
    lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows)
    return "\n".join(lines)


def section(title, heading, columns, rows):
    print(f"\n### {title}\n")
    print(table(heading, columns, rows))


def agreement(snr):
    return f"{0.5 + math.atan(math.sqrt(2) * snr) / math.pi:.0%}"


def print_report(report, display):
    for seed_set, card in report.items():
        rows = display[seed_set]
        checkpoints = card["checkpoints"]
        trials = list(checkpoints)
        print(f"\n# Benchmark summary for {seed_set} seeds\n")
        sessions = {(*listener_key(row), row["strategy"]) for row in rows}
        print(f"{len(sessions)} sessions across {len({listener_key(row) for row in rows})} listeners.")
        by_strategy = group_by(rows, lambda row: row["strategy"])
        names = sorted(by_strategy)

        def history(title, metric, keep=lambda row: True):
            by_cell = group_by((row for row in rows if keep(row)), lambda row: (row["strategy"], row["trial"]))
            if any(finite(metric(row)) for group in by_cell.values() for row in group):
                section(title, "Strategy", trials,
                        [[name, *(average(metric(row) for row in by_cell[name, trial]) for trial in trials)]
                         for name in names])

        section("Ranking accuracy as a share of the PCA ceiling", "Strategy", trials,
                [[name, *(checkpoints[trial]["strategies"].get(name, {}).get("accuracy") for trial in trials)]
                 for name in names])
        real = lambda row: row["family"] != "null"
        history("Top-20 recall", lambda row: row.get("top20_recall"), real)
        history("Shortlist regret for the original diverse top 10", lambda row: row.get("shortlist_regret"), real)
        history("Excess log-loss on held-out pairs (bits)", lambda row: row.get("excess_logloss"))
        history("Liked areas found with the original diverse top 10", lambda row: row.get("mode_coverage"))
        history("Liked areas found with the plain top 10",
                lambda row: row["shortlists"].get("plain", {}).get("mode_coverage"))
        history("Invented confidence on no-preference listeners", lambda row: row.get("overconfidence"),
                lambda row: row["family"] == "null")

        final = [row for row in rows if row["trial"] == trials[-1] and real(row)]
        snr_by_cell = group_by(final, lambda row: (row["strategy"], listener_key(row)[2]))
        snrs = sorted({listener_key(row)[2] for row in final})
        if snrs:
            section(f"Accuracy by random-pair consistency at {trials[-1]} comparisons", "Strategy",
                    list(map(agreement, snrs)),
                    [[name, *(average(per_family(snr_by_cell[name, snr]).values()) for snr in snrs)]
                     for name in names])

        listeners = {}
        for row in rows:
            listeners.setdefault(listener_key(row), row)
        ceilings = []
        for family, group in sorted(group_by(listeners.values(), lambda row: row["family"]).items()):
            values = [row["ceiling_pc"] for row in group if finite(row["ceiling_pc"])]
            if values:
                ceilings.append([family, mean(values), min(values), max(values),
                                 average(row.get("ceiling_raw") for row in group)])
        if ceilings:
            section("Ceiling by family", "Family", ["PCA mean", "PCA min", "PCA max", "All inputs mean"], ceilings)
        section("Seconds per session", "Strategy", ["Mean"],
                [[name, average(row.get("seconds") for row in
                                {listener_key(row): row for row in group}.values())]
                 for name, group in sorted(by_strategy.items())])

        for trial, checkpoint in checkpoints.items():
            scores = checkpoint["strategies"]
            section(f"Scorecard at {trial} comparisons", "Strategy",
                    ["Accuracy", "Worst family", "Worst family accuracy", "Honesty"],
                    [[name, data["accuracy"], data["worst_family"], data["worst_family_accuracy"], data["honesty"]]
                     for name, data in scores.items()])
            section("Shortlist scorecard", "Strategy",
                    ["Variant", "Liked areas found", "Regret", "Composite"],
                    [[name, variant, values["mode_coverage"], values["shortlist_regret"], values["composite"]]
                     for name, data in scores.items() for variant, values in data["shortlists"].items()])
            families = sorted({family for data in scores.values() for family in data["per_family"]})
            if families:
                section("Accuracy by family", "Strategy", [*families, "Worst family accuracy"],
                        [[name, *(data["per_family"].get(family) for family in families), data["worst_family_accuracy"]]
                         for name, data in scores.items()])
            pairs = checkpoint["paired_differences"]
            if pairs:
                section(f"Paired differences against {card['reference']} (95% bootstrap intervals)", "Strategy",
                        ["Metric", "Difference", "Lower", "Upper", "Listeners"],
                        [[name, metric, delta["difference"], delta["low"], delta["high"], delta["n"]]
                         for name, data in pairs.items() for metric, delta in data.items()])

        if card["tuning_composite"]:
            section("Tuning composite averaged over 100 and 200 comparisons", "Strategy", ["Variant", "Composite"],
                    [[name, variant, value] for name, scores in sorted(card["tuning_composite"].items())
                     for variant, value in scores.items()])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--seed-set", choices=SEED_SETS)
    parser.add_argument("--strategies", nargs="+")
    parser.add_argument("--reference", default="random")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        rows = (row for path in args.paths for row in read_rows(path)
                if args.seed_set is None or row.get("seed_set", "pilot") == args.seed_set)
        report, display = summarize(rows, args.strategies, args.reference)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not report:
        parser.error("no matching result rows")
    if args.json:
        print(json.dumps({"seed_sets": report}, indent=2, allow_nan=False))
    else:
        print_report(report, display)


if __name__ == "__main__":
    main()
