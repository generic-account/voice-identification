"""Report family-balanced scores and paired listener differences across result files."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .listeners import HELDOUT_FAMILIES
from .results import SEED_SETS, config_key, listener_key, read_rows, resume_key, session_budget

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
    """Join both ceilings before filtering strategies, including the archived pilot baseline."""
    ceilings, raw_ceilings = {}, {}
    for row in rows:
        key = listener_key(row)
        for name, caps in (("ceiling", ceilings), ("ceiling_pcs", ceilings), ("ceiling_raw", raw_ceilings)):
            value = row.get(name)
            if finite(value):
                caps[key] = max(value, caps.get(key, -math.inf))
    for row in rows:
        key = listener_key(row)
        cap = ceilings.get(key)
        spearman = row.get("spearman")
        value = (spearman / cap if row["family"] != "null" and finite(spearman)
                 and cap is not None and cap > 0 else None)
        yield {**row, "accuracy": value, "shortlists": variants(row),
               "ceiling_pc": cap, "ceiling_raw": raw_ceilings.get(key)}


def per_family(rows, metric):
    scores = {family: average(metric(row) for row in group)
              for family, group in sorted(group_by(rows, lambda row: row["family"]).items())}
    return {family: value for family, value in scores.items() if value is not None}


def family_average(rows, metric):
    return average(per_family(rows, metric).values())


def score(rows, *, include_composite=True):
    family_scores = per_family(rows, lambda row: row["accuracy"])
    accuracy = average(family_scores.values())
    worst = min(family_scores, key=family_scores.get, default=None)
    worst_score = family_scores.get(worst)
    honesty = family_average((row for row in rows if row["family"] == "null"),
                             lambda row: row.get("overconfidence"))
    real = [row for row in rows if row["family"] != "null"]
    shortlists = {}
    for name in sorted({name for row in rows for name in row["shortlists"]}):
        coverage = family_average(real, lambda row: row["shortlists"].get(name, {}).get("mode_coverage"))
        regret = family_average(real, lambda row: row["shortlists"].get(name, {}).get("shortlist_regret"))
        terms = (accuracy, worst_score, coverage, None if regret is None else 1 - regret)
        shortlists[name] = {
            "mode_coverage": coverage,
            "shortlist_regret": regret,
            "composite": mean(terms) if include_composite and all(value is not None for value in terms) else None,
        }
    result = {"accuracy": accuracy, "worst_family": worst, "worst_family_accuracy": worst_score,
              "honesty": honesty, "per_family": family_scores, "shortlists": shortlists}
    if not include_composite:
        result["mode_coverage_oracle"] = family_average(real, lambda row: row.get("mode_coverage_oracle"))
    return result


def interval(point, samples, count):
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"difference": float(point), "low": float(low), "high": float(high), "n": count}


def paired_family_bootstrap(pairs, metric):
    """Use the same resampled listeners for both strategies within each family."""
    groups = defaultdict(list)
    for candidate, reference in sorted(pairs, key=lambda pair: listener_key(pair[0])):
        a, b = metric(candidate), metric(reference)
        if finite(a) and finite(b):
            groups[candidate["family"]].append((a, b))
    rng = np.random.default_rng(0)
    points, samples = [], []
    count = 0
    for _, values in sorted(groups.items()):
        values = np.array(values)
        count += len(values)
        points.append(values.mean(axis=0))
        indexes = rng.integers(len(values), size=(BOOTSTRAPS, len(values)))
        samples.append(values[indexes].mean(axis=1))
    return points, samples, count


def paired_means(pairs, metric):
    points, samples, count = paired_family_bootstrap(pairs, metric)
    if count:
        a, b = np.mean(points, axis=0)
        a_samples, b_samples = np.mean(samples, axis=0).T
        return interval(a - b, a_samples - b_samples, count)
    return None


def paired_accuracy(pairs):
    points, samples, count = paired_family_bootstrap(pairs, lambda row: row["accuracy"])
    if not count:
        return {}
    acc = np.mean(points, axis=0)
    worst = np.min(points, axis=0)
    acc_samples = np.mean(samples, axis=0)
    worst_samples = np.min(samples, axis=0)
    return {"accuracy": interval(acc[0] - acc[1], acc_samples[:, 0] - acc_samples[:, 1], count),
            "worst_family_accuracy": interval(worst[0] - worst[1], worst_samples[:, 0] - worst_samples[:, 1], count)}


def paired_differences(rows, reference):
    baseline = {(*listener_key(row), session_budget(row)): row for row in reference}
    pairs = []
    for row in rows:
        other = baseline.get((*listener_key(row), session_budget(row)))
        if other is not None:
            pairs.append((row, other))

    result = paired_accuracy(pairs)
    honesty = paired_means(pairs, lambda row: row.get("overconfidence") if row["family"] == "null" else None)
    if honesty is not None:
        result["honesty"] = honesty
    for name in sorted({name for row in rows for name in row["shortlists"]}):
        for metric in ("mode_coverage", "shortlist_regret"):
            def value(row):
                return row["shortlists"].get(name, {}).get(metric) if row["family"] != "null" else None

            diff = paired_means(pairs, value)
            if diff is not None:
                result[f"{name} {metric}"] = diff
    return result


def check_sessions(rows, seed_set):
    """Each reported seed set has a single budget and config per strategy name."""
    budgets = {session_budget(row) for row in rows}
    if len(budgets) > 1:
        choices = ", ".join(map(str, sorted(budgets)))
        raise ValueError(f"{seed_set} seed set has multiple session budgets ({choices}). Select one with --budget.")
    configs = {}
    for row in rows:
        name = row["strategy"]
        config = config_key(row)
        previous = configs.setdefault(name, config)
        if (previous is None) != (config is None):
            raise ValueError(f"{seed_set} seed set has {name!r} rows both with and without strategy_config")
        if previous != config:
            raise ValueError(f"{name!r} identifies multiple configs in the {seed_set} seed set")
    return budgets.pop()


def checkpoint_scores(visible, baseline, reference, *, include_composite):
    checkpoints = {}
    for trial, checkpoint in sorted(group_by(visible, lambda row: row["trial"]).items()):
        by_strategy = sorted(group_by(checkpoint, lambda row: row["strategy"]).items())
        checkpoints[trial] = {
            "strategies": {name: score(items, include_composite=include_composite) for name, items in by_strategy},
            "paired_differences": {name: diffs for name, items in by_strategy
                                   if name != reference and (diffs := paired_differences(items, baseline[trial]))},
        }
    return checkpoints


def summarize(rows, strategies=None, reference="random", *, budget=None):
    unique = {resume_key(row): row for row in rows if budget is None or session_budget(row) == budget}
    groups = group_by(unique.values(), lambda row: row.get("seed_set", "pilot"))
    report, display = {}, {}
    for seed_set, group in sorted(groups.items()):
        if strategies is not None and not any(row["strategy"] in strategies for row in group):
            continue
        group_budget = check_sessions(group, seed_set)
        group = list(accuracy_rows(group))
        visible = [row for row in group if strategies is None or row["strategy"] in strategies]
        display[seed_set] = visible
        baseline = group_by((row for row in group if row["strategy"] == reference), lambda row: row["trial"])
        families = group_by(visible, lambda row: row["family"] in HELDOUT_FAMILIES)
        checkpoints = checkpoint_scores(families[False], baseline, reference, include_composite=True)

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
        report[seed_set] = {"budget": group_budget, "reference": reference,
                            "checkpoints": checkpoints, "tuning_composite": composite}
        if families[True]:
            report[seed_set]["heldout"] = {
                "checkpoints": checkpoint_scores(families[True], baseline, reference, include_composite=False),
            }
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
        print(f"\n# Benchmark summary for {seed_set} seeds\n")
        families = group_by(display[seed_set], lambda row: row["family"] in HELDOUT_FAMILIES)
        if families[False]:
            print_scorecard(families[False], card, card["checkpoints"], include_composite=True)
        if families[True]:
            print("\n## Held-out wild tastes\n")
            print_scorecard(families[True], card, card["heldout"]["checkpoints"], include_composite=False)


def print_scorecard(rows, card, checkpoints, *, include_composite):
    trials = list(checkpoints)
    sessions = {(*listener_key(row), row["strategy"]) for row in rows}
    print(f"{len(sessions)} sessions across {len({listener_key(row) for row in rows})} listeners "
          f"with a budget of {card['budget']} comparisons.")
    by_strategy = group_by(rows, lambda row: row["strategy"])
    names = sorted(by_strategy)

    def history(title, metric, keep=lambda row: True):
        by_cell = group_by((row for row in rows if keep(row)), lambda row: (row["strategy"], row["trial"]))
        if any(finite(metric(row)) for group in by_cell.values() for row in group):
            section(title, "Strategy", trials,
                    [[name, *(family_average(by_cell[name, trial], metric) for trial in trials)]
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
                [[name, *(family_average(snr_by_cell[name, snr], lambda row: row["accuracy"]) for snr in snrs)]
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
    timings = []
    for name, group in sorted(by_strategy.items()):
        sessions = {listener_key(row): row for row in group}.values()
        timings.append([name, family_average(sessions, lambda row: row.get("seconds")),
                        family_average(sessions, lambda row: row.get("ceiling_seconds"))])
    section("Seconds per session", "Strategy", ["Comparison loop mean", "Ceiling calculation mean"], timings)

    for trial, checkpoint in checkpoints.items():
        scores = checkpoint["strategies"]
        section(f"Scorecard at {trial} comparisons", "Strategy",
                ["Accuracy", "Worst family", "Worst family accuracy", "Honesty"],
                [[name, data["accuracy"], data["worst_family"], data["worst_family_accuracy"], data["honesty"]]
                 for name, data in scores.items()])
        coverage_columns = ["Liked areas found"]
        if not include_composite:
            coverage_columns.append("Liked areas found by the true top 10")
        section("Shortlist scorecard", "Strategy",
                ["Variant", *coverage_columns, "Regret"] + (["Composite"] if include_composite else []),
                [[name, variant, values["mode_coverage"],
                  *([] if include_composite else [data["mode_coverage_oracle"]]),
                  values["shortlist_regret"], *([values["composite"]] if include_composite else [])]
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

    if include_composite and card["tuning_composite"]:
        section("Tuning composite averaged over 100 and 200 comparisons", "Strategy", ["Variant", "Composite"],
                [[name, variant, value] for name, scores in sorted(card["tuning_composite"].items())
                 for variant, value in scores.items()])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--seed-set", choices=SEED_SETS)
    parser.add_argument("--budget", type=int, help="select a session budget (archived pilot rows use 200)")
    parser.add_argument("--strategies", nargs="+")
    parser.add_argument("--reference", default="random")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        rows = (row for path in args.paths for row in read_rows(path)
                if args.seed_set is None or row.get("seed_set", "pilot") == args.seed_set)
        report, display = summarize(rows, args.strategies, args.reference, budget=args.budget)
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
