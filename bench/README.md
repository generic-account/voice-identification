# Voice preference benchmark

Run from the repository root with Python and the packages in `requirements-bench.txt`. The benchmark reads the exported `voices.json` via `BENCH_VOICES`, then checks `$BURST_DATA/voices/voices.json` before falling back to `data/explorer/voices.json`.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s bench/tests -v
OPENBLAS_NUM_THREADS=1 python -m bench.run --seed-set pilot --families monotone \
  --snr 2 --reps 1 --budget 50 --strategies gp-bald --workers 1 --out /tmp/pilot-check.jsonl
```

## Round 2

Give each model and acquisition family its own tuning budget. Use successive halving within each family on `tune` seeds, with fresh listeners and fewer configurations each round. Then freeze the finalists and their shortlist variants and evaluate them at up to 400 comparisons on `confirm` seeds. Reserve `pilot` for reproducing the archived experiment. A listener's drift and fatigue depend on the total session budget, so use the same budget for strategies being compared.

`--reps` sets the base count per family and noise level. `--family-reps multi=4` gives `multi` four times that count. `--first-rep` is the first actual rep number for each family. To keep tuning rounds disjoint, start the next round at or beyond the previous first rep plus its largest expanded count. For example, a round starting at 0 with 8 reps and `multi=4` ends before rep 32.

Each row records the seed set, strategy config, session budget, listener, checkpoint, and results. Rerunning with the same output path fills missing checkpoints. Use separate output files for different budgets or for reruns of archived pilot rows, which predate the budget and configuration fields. The summarizer reads archived pilot rows as `pilot`.

### Strategy configuration

A config file contains a JSON list, for example:

```json
[
  {"name": "random", "model": "gp", "rule": "random", "epsilon": 0},
  {
    "name": "gp-mix-even",
    "model": "gp",
    "model_options": {},
    "rule": "mix",
    "epsilon": 0.15,
    "rule_options": {
      "warmup": 40,
      "mix": {"bald": 0.5, "thompson": 0.5}
    }
  }
]
```

With `--config`, all entries in the file run by default. `configs/round2-acquisition-grid.json` is an example first tuning round: a small grid for each rule family, `random` as the reference, and BALD mixes.

### Pair rules and their knobs

Each rule can be used alone, as a `mix` weight or in a `schedule` stage. Its knobs go in `rule_options.<rule>`, so each rule in a mix keeps its own settings, for example `"rule_options": {"mix": {"bald": 0.5, "modes": 0.5}, "modes": {"radius": 0.8}}`. Unknown knobs, bad values and knobs for a rule the strategy never uses are rejected. Defaults are in parentheses.

| Rule | What it pairs | Knobs |
|---|---|---|
| `random`, `coverage` | a random unasked pair; the least-heard voices | none |
| `bald` | the pair with the most information about the whole taste (exact search) | none |
| `eubo` | the pair with the highest expected best utility (exact search) | `k` (none): at least one voice in the top k by mean |
| `thompson` | the winner of one posterior draw against the winner of another | `temperature` (1): scales each draw's deviation from the mean; `draws` (1): with k > 1, the second voice is the one that beats the first in most of k draws |
| `top-two-thompson` | Russo's top-two Thompson for duels: a draw's winner against a resampled, different winner | `beta` (0.5): the chance of keeping the first winner as leader; otherwise the leader is a resampled winner and the first is excluded; `temperature` (1) |
| `thompson-vs-best` | the posterior-mean leader against a Thompson winner | `k` (1): the leader is drawn from the top k by mean; `temperature` (1) |
| `maxinfo` | the pair with the most information about which voice is best, estimated from posterior draws among voices that win a draw | `draws` (64), `candidates` (32): pool size |
| `ucb` | the highest mean + beta·sd against the voice with the highest UCB of the difference | `beta` (2) |
| `maxvar` | the pair with the largest variance of the difference | `top_fraction` (1): only voices in that top share by mean + beta·sd; `beta` (2) |
| `modes` | winners of posterior draws are clustered into areas; the two areas with the most win mass that no recent comparison linked are paired; when none remain, the leading area meets the most promising voice outside all of them | `draws` (64), `radius` (0.5, times the median voice distance in PC space), `recent` (10 comparisons), `beta` (2) |

Every rule returns an unasked pair in random presentation order and falls back to the next best choice, then to a random pair. The built-in pilot strategies (`gp-thompson`, `gp-hybrid`) keep the pilot's Thompson behaviour, which plays the first draw's winner first, so archived results reproduce. `rule_options.explore` (`random` or `coverage`) sets what an epsilon trial does, and `rule_options.epsilon_decay` (1) multiplies epsilon by decay^trial. `python -m bench.time_rules --voices PATH` times one pick per rule at 400 comparisons. Posterior draws cost about 1.4 ms each, so `maxinfo` and `modes` take about 1.5 ms per draw. Keep `draws` at 80 or below to stay under 150 ms. Give each configuration a distinct name. In local runs, `--strategies` can select configured names or built-in strategies. Include the reference strategy in each tuning round if you want paired differences. Model options are forwarded to the model. Rule options accept a warmup length, mix weights, and an optional schedule such as `[{"start": 0, "rule": "bald"}, {"start": 40, "rule": "thompson"}]`. A schedule overrides the base rule at the specified zero-based comparison indices. The mix rule starts with BALD for the warmup length, then samples from the weights on trials that do not use epsilon exploration. The built-in hybrid retains its original cycle.

## Burst workflow

The worker needs the registered `voices` dataset with `voices.json` at its root. Put the strategy config and generated TOML grid in the repository where burst can package them. From the repository root, with `round2-tune.json` containing the strategies for this round:

```sh
OPENBLAS_NUM_THREADS=1 python -m bench.shard --config round2-tune.json \
  --seed-set tune --reps 8 --first-rep 0 --budget 200 --family-reps multi=4 \
  --shards 12 --out round2-grid.toml
burst sweep round2-grid.toml --workers 3
burst collect RUN_ID --outputs
python -m bench.merge ~/logs/burst/RUN_ID --out /tmp/round2-tune.jsonl
python -m bench.summarize /tmp/round2-tune.jsonl --seed-set tune --reference random
python -m bench.summarize /tmp/round2-tune.jsonl --seed-set tune --reference random --json
```

Supply the run ID from `burst sweep` to `burst collect`. For a delegated run, use the returned `results_dir` as the merge input if burst collected the outputs into the worktree. Apply the same loop to each tuning round and then to the frozen confirmation config. Look at the family scores and liked areas alongside the composite when comparing finalists.

## Reading the scorecard

Accuracy is Spearman divided by the listener's PCA ceiling, averaged with equal weights across non-null families. The worst family is the lowest of those family means. The all-input ceiling uses the standardized PCs plus the rank-normalized measurements and provides a second ceiling for diagnosis.

Shortlist scores cover the plain top 10, four spacing thresholds, local maxima on each of two nearest-neighbor graphs, and a shortlist based on 64 posterior draws. Spacing, graph, and draw variants fill any remaining slots from the plain ranking. Liked areas found is averaged over listeners with at least two areas, including those in the shared and idiosyncratic families. Regret is measured for listeners with a taste. Honesty is mean absolute deviation from 0.5 on null listeners.

The tuning composite equally weights accuracy, worst-family accuracy, liked areas found, and one minus regret, then averages the 100- and 200-comparison scores for each shortlist variant. Paired differences are candidate minus reference, with 95% bootstrap intervals on matched listeners. Lower regret and lower invented confidence are improvements. `--strategies` filters the displayed strategies while retaining the chosen reference for pairing. The report keeps seed sets in distinct sections when given multiple files.
