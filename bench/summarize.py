"""Summarize benchmark results into Markdown tables.

Usage: python -m bench.summarize data/bench/pilot.jsonl > data/bench/pilot.md

Main score: ranking accuracy as a share of the ceiling (Spearman / ceiling),
since taste outside the PCA components cannot be learned by any model here.
"""

import sys

import pandas as pd


def table(frame, digits=2):
    """Markdown table without the tabulate package."""
    frame = frame.round(digits)
    header = [str(frame.index.name or "")] + [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for index, values in frame.iterrows():
        cells = ["" if pd.isna(v) else f"{v:.{digits}f}" for v in values]
        lines.append("| " + " | ".join([str(index), *cells]) + " |")
    return "\n".join(lines)


def by_last(frame, ascending=False):
    return frame.sort_values(frame.columns[-1], ascending=ascending) if len(frame.columns) else frame


def main(path):
    rows = pd.read_json(path, lines=True)
    rows["ceiling"] = rows.groupby(["family", "snr", "rep"])["ceiling"].transform("max")
    rows["relative"] = rows["spearman"] / rows["ceiling"]
    real = rows[rows.family != "null"]
    checkpoints = sorted(rows.trial.unique())
    sessions = rows.groupby(["family", "snr", "rep", "strategy"]).ngroups
    print(f"# Benchmark summary: {path}\n")
    print(f"{sessions} sessions, {rows.rep.nunique()} listeners per family and noise level. "
          f"Checkpoints: {', '.join(map(str, checkpoints))} comparisons.\n")

    print("## Ranking accuracy (share of ceiling), all listeners with a taste\n")
    print(table(by_last(real.pivot_table(index="strategy", columns="trial", values="relative"))))

    print("\n## Top-20 recall\n")
    print(table(by_last(real.pivot_table(index="strategy", columns="trial", values="top20_recall"))))

    print("\n## Shortlist regret (best of the diverse top 10; 0 = contains the favorite, 1 = average voice)\n")
    print(table(by_last(real.pivot_table(index="strategy", columns="trial", values="shortlist_regret"), ascending=True)))

    print("\n## Excess log-loss on held-out pairs (bits; 0 = knows the true choice odds)\n")
    print(table(by_last(rows.pivot_table(index="strategy", columns="trial", values="excess_logloss"), ascending=True), 3))

    for trial in [t for t in (100, checkpoints[-1]) if t in checkpoints]:
        at = real[real.trial == trial]
        print(f"\n## By listener family, share of ceiling at {trial} comparisons\n")
        by_family = at.pivot_table(index="strategy", columns="family", values="relative")
        by_family["worst family"] = by_family.min(axis=1)
        print(table(by_family.sort_values("worst family", ascending=False)))

    final = real[real.trial == checkpoints[-1]]
    print(f"\n## By noise level (random-pair consistency), share of ceiling at {checkpoints[-1]}\n")
    print(table(final.pivot_table(index="strategy", columns="snr", values="relative")
                .rename(columns=lambda snr: {0.5: "70%", 0.7: "75%", 1.4: "85%", 2.1: "90%"}[round(snr, 1)])))

    modes = rows.dropna(subset=["mode_coverage"]) if "mode_coverage" in rows else rows.iloc[:0]
    if len(modes):
        print("\n## Liked areas found (listeners with 2+ areas): diverse shortlist / plain top 10\n")
        diverse = by_last(modes.pivot_table(index="strategy", columns="trial", values="mode_coverage"))
        plain = modes.pivot_table(index="strategy", columns="trial", values="mode_coverage_plain")
        print(table(diverse))
        print("\nPlain top 10, for comparison:\n")
        print(table(plain.loc[diverse.index]))

    null = rows[rows.family == "null"]
    if len(null):
        print("\n## No-preference listeners: invented confidence (mean |P - 0.5| on held-out pairs; 0 is honest)\n")
        print(table(by_last(null.pivot_table(index="strategy", columns="trial", values="overconfidence"), ascending=True), 3))

    print("\n## Ceiling by family (best any component-based model could do)\n")
    ceilings = rows.drop_duplicates(["family", "snr", "rep"]).groupby("family")["ceiling"].describe()[["mean", "min", "max"]]
    print(table(ceilings))

    print("\n## Seconds per session\n")
    print(table(rows.drop_duplicates(["family", "snr", "rep", "strategy"]).groupby("strategy")["seconds"].mean().to_frame(), 1))


if __name__ == "__main__":
    main(sys.argv[1])
