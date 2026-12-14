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

With `--config`, all entries in the file run by default. `configs/round2-acquisition-grid.json` is an example first tuning round with 51 strategies. It has 3–6 settings for each rule family, `random` as the reference, and BALD mixes with warmups of 20 and 40. Exploration settings are varied on BALD, Thompson and EUBO.

### Pair rules and their knobs

Each rule can be used alone, as a `mix` weight or in a `schedule` stage. Its knobs go in `rule_options.<rule>`, so each rule in a mix keeps its own settings, for example `"rule_options": {"mix": {"bald": 0.5, "modes": 0.5}, "modes": {"radius": 0.8}}`. Unknown knobs and bad values are rejected. So is anything that cannot take effect: knobs for a rule the strategy never reaches, a zero mix weight, `mix` weights without a mix stage, `warmup` without a mix or hybrid stage, `explore` or `epsilon_decay` when epsilon is 0 or every stage is `random` or `coverage`, `maxvar.beta` with `top_fraction` 1, and `maxinfo.radius` without area conditioning. `model` must be a family that `model.py` knows. Defaults are in parentheses.

| Rule | What it pairs | Knobs |
|---|---|---|
| `random`, `coverage` | a random unasked pair; the least-heard voices | none |
| `bald` | the pair with the most information about the whole taste (exact search), allowing for the model's lapse | none |
| `eubo` | the pair with the highest expected best utility (exact search) | `k` (none): at least one voice in the top k by mean |
| `thompson` | the winner of one posterior draw against the winner of another | `temperature` (1): scales each draw's deviation from the mean; `draws` (1): with k > 1, the second voice is the one that beats the first in most of k draws |
| `top-two-thompson` | Russo's top-two Thompson for duels: a draw's winner against a resampled, different winner | `beta` (0.5): the chance of keeping the first winner as leader; otherwise the leader is a resampled winner and the first is excluded; `temperature` (1) |
| `thompson-vs-best` | the posterior-mean leader against a Thompson winner | `k` (1): the leader is drawn from the top k by mean; `temperature` (1) |
| `maxinfo` | the pair with the most information about where the best voice is, estimated from posterior draws among the candidate voices (most wins, then highest mean + 2 sd, then random) | `draws` (64, at least 16), `candidates` (32): pool size; `condition` (`cluster`): `cluster` groups draws by the area their winner falls in, `value` by quantile bins of the best value f* (MES-style); `radius` (1.0, `cluster` only, as in `modes`) |
| `ucb` | the highest mean + beta·sd against the voice with the highest UCB of the difference | `beta` (2) |
| `maxvar` | the pair with the largest variance of the difference | `top_fraction` (1): only voices in that top share by mean + beta·sd; `beta` (2) |
| `modes` | winners of posterior draws are clustered into areas; the two areas with the most win mass that no recent comparison linked are paired; when none remain, the leading area meets the most promising voice outside all of them | `draws` (64), `radius` (1.0, times the median voice distance in PC space), `recent` (10 comparisons), `beta` (2) |

Every rule returns an unasked pair in random presentation order and falls back to the next best choice, then to a random pair. The built-in strategies in `STRATEGIES` are marked as archived and keep the pilot's behaviour so archived results reproduce: Thompson plays the first draw's winner first, coverage plays the less-heard voice first, and BALD ignores the lapse. A config entry is never archived, even if it reuses a built-in name. Rules read the lapse from `model.posterior.lapse`, then `model.lapse`, and otherwise use `MODEL_LAPSE`. `rule_options.explore` (`random` or `coverage`) sets what an epsilon trial does. `rule_options.epsilon_decay` (1) multiplies epsilon by decay^trial, counting from trial 0, warmup trials included. Warmup trials explore like any other trial.

Radii are multiples of the median distance between voices in the 10 PCs. On the real pool, a voice's nearest neighbour sits at about 0.38 times the median (5–95%: 0.27–0.53), so 0.5 leaves almost every winner in an area of its own. Within reach are about 20% of voices at 0.8, 52% at 1.0 and 80% at 1.2. In 100-trial `modes` sessions this gave about 20, 8 and 4–5 areas. The outside-the-areas branch fired in 0–5% of trials at 1.0 and in 13–72% at 1.2, depending on `recent`.

`maxinfo` conditions on the area of the best voice rather than on the voice itself. With hundreds of plausible winners, most draws win only once, and a plug-in estimate conditioned on the exact winner collapses to BALD. Every group holds at least 8 draws, and the estimate is jackknife-corrected.

`python -m bench.time_rules --voices PATH` times one pick per rule at 400 comparisons. `--config FILE` times every rule that each configured strategy can reach, with its knobs. Posterior draws cost 1.4–1.7 ms each, depending on the machine, and dominate `maxinfo` and `modes`. The maxinfo estimate itself adds about 5 ms at 32 candidates and 15 ms at 48. Keep `draws` at 72 or below to stay under 150 ms. At 80, one run of the time check reached 157 ms. Give each configuration a distinct name. In local runs, `--strategies` can select configured names or built-in strategies. Include the reference strategy in each tuning round if you want paired differences. Model options are forwarded to the model. Rule options accept a warmup length, mix weights, and an optional schedule such as `[{"start": 0, "rule": "bald"}, {"start": 40, "rule": "thompson"}]`. A schedule overrides the base rule at the specified zero-based comparison indices. The mix rule starts with BALD for the warmup length, then samples from the weights. Epsilon exploration applies throughout, including during warmup. The built-in hybrid retains its original cycle.

`python -m bench.replay_scales` is a diagnostic, not part of the benchmark. It collects one session's votes with a reference strategy, refits each configured model cold on those same votes, and compares their shortlists' liked-area coverage and their calibration by distance to the compared voices. The defaults use the multi-scale grid and tune reps 90–93.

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

## Held-out wild tastes

Use `configs/holdout-check.toml` to confirm a frozen rule on `holdout` seeds. The grid pairs the page rule with the built-in `random` strategy for six listeners per family and SNR, at 400 comparisons each. Wild families require `holdout` seeds, which are reserved for these families. The Markdown report gives them a dedicated scorecard, and JSON places their checkpoints under `heldout`. The tuning composite uses the standard families.

The wild generators and their all-input ceilings omit absolute-loudness measurements. `wild-mix` includes one standard-family taste at a 10–35% variance weight. Liked areas use up to four of the highest qualifying basins on a 10-nearest-neighbor graph of standardized PCs and raw measurements without absolute loudness. Each basin needs at least three voices in the top utility decile and a peak at least 75% of the way from mean to best utility. Wild coverage includes every listener with at least one eligible basin. For any listener with areas, `mode_coverage_oracle` gives the fraction covered by the 10 highest-utility voices at that checkpoint, breaking utility ties by pool order. The held-out shortlist scorecard shows this alongside strategy coverage.

Calibration used the 857-voice pool and 24 draws per family with `SeedSequence([0x57494C44, family_index, rep])`, indexed in `HELDOUT_FAMILIES` order. The ceiling table uses the revised wild generators and initial utility.

| Family | PCA ceiling mean | All-input ceiling mean | All-input ceiling 10th–90th percentile |
|---|---:|---:|---:|
| `wild-gp` | 0.479 | 0.626 | 0.431–0.804 |
| `wild-net` | 0.618 | 0.837 | 0.753–0.952 |
| `wild-tree` | 0.497 | 0.572 | 0.471–0.651 |
| `wild-mix` | 0.524 | 0.683 | 0.573–0.825 |

The same cross-validation with a linear-only kernel reached 0.95 Spearman for two of the 24 network draws and zero draws in each of the other families.

| Family | Liked areas before, mean (range) | Liked areas after, mean (range) | True top-10 coverage before | True top-10 coverage after |
|---|---:|---:|---:|---:|
| `wild-gp` | 9.00 (4–13) | 3.38 (2–4) | 0.575 | 1.000 |
| `wild-net` | 8.42 (2–14) | 3.50 (1–4) | 0.686 | 0.990 |
| `wild-tree` | 8.96 (4–14) | 3.50 (1–4) | 0.573 | 1.000 |
| `wild-mix` | 8.79 (3–12) | 3.42 (1–4) | 0.684 | 1.000 |

Coverage in this table uses the initial utility. After 400 comparisons' worth of simulated drift, mean true top-10 coverage ranged from 0.917 to 1.000 across families. Among the 91 draws with multiple areas, the best voice and its nine nearest neighbors always missed at least one area.
