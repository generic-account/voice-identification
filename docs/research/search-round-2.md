# Search strategy, round 2: plan and protocol

Written 2026-12-14, before any round-2 results exist. The pilot (`data/bench/pilot.md`, summarized
in `HANDOFF.md`) compared strategies with default settings. This round tunes each approach
properly before comparing them, and guards against picking a winner from one noisy sweep.

## Owner's constraints
- Explore and exploit. No approach is dropped on its default settings: each family gets its own
  tuning budget first.
- No "build many variants, keep the best of one sweep" selection: that rewards luck.
- Do not model taste drift over time in this round. The simulated listeners keep their existing
  drift nuisance so results stay comparable, but no strategy is built or tuned for drift.
- Model choices must be justified by the benchmark, including "liked areas found" and the worst
  family, not only averages (`AGENTS.md`).

## Protocol
1. **Seed sets.** Listener seeds are split into disjoint sets:
   - `pilot`: the pilot's seeds, kept so old results can be reproduced;
   - `tune`: used for every tuning decision;
   - `confirm`: never looked at until the finalists are frozen. Each finalist runs once on it.
2. **Tuning inside each family.** Each approach family (a model plus an acquisition rule) has a
   small grid of its own settings. Settings are narrowed by successive halving, and every round
   draws **new** `tune` listeners, so a setting that won by luck is re-tested on fresh listeners.
   Several settings survive each cut, not just one.
3. **Comparison across families** happens only on `confirm` seeds, between frozen finalists
   (the best tuned setting of each family, plus random pairs as the reference). Differences are
   paired by listener, with bootstrap 95% intervals.
4. **Scorecard.** No single number decides. Each strategy is scored on, at 100 and 200 comparisons
   (400 for finalists):
   - accuracy: Spearman with the true taste, as a share of that listener's ceiling, averaged over
     taste families;
   - worst family: the lowest family average of that accuracy;
   - liked areas found: share of a multi-area listener's areas present in the shortlist;
   - shortlist regret: how far the best shortlisted voice is from the favourite;
   - honesty (a constraint): invented confidence for listeners with no preference must stay near
     the random-pairs level.

   For tuning within a family, the composite is the unweighted mean of accuracy, worst family,
   areas found and (1 − regret) at 100 and 200 comparisons. Final choices look at the whole
   scorecard and the trade-offs, not the composite alone.
5. **Enough listeners with several liked areas.** The pilot had only 14. Multi-area listeners are
   oversampled so the areas-found intervals are usable.

## What is being tried
- **Models** (`bench/model.py`): per-axis length scales (ARD) learned by evidence; learned linear
  share, per-voice share and lapse; averaging over kernel settings instead of taking the single
  best; richer inputs (more components, all measurements); additive kernels.
- **Pair picking** (`bench/strategies.py`): BALD, Thompson sampling and its variants, EUBO,
  information about the best voice, and tuned mixes with a tuned share of random pairs.
- **Shortlist** (separate from pair picking): plain top 10, spacing at several widths, local
  maxima of the predicted taste on a nearest-neighbour graph, and favourites of posterior draws.

## Caveat on richer inputs
Simulated tastes are built from the same 88 measurements. A model that sees all of them gets an
advantage on the "outside the components" family that a real listener may not grant, because
real taste also depends on things none of the measurements capture. Models with richer inputs
must therefore also hold up on the per-voice ("idiosyncratic") family, and this caveat is reported
with any result that favours them.

## Log

### Model fix before tuning (commits b052098, cfccf9a)
Optional models now choose settings by the observed-Hessian Laplace evidence. The Fisher version
picked lapse 0.15 and scale 4 in every run. An independent review found no correctness bugs.
Still open: whether the Hessian evidence is biased the other way (toward lapse 0 and small
scales). `bench/evidence_check.py` (in progress) compares Hessian, Fisher and EP against an
importance-sampled reference; EP evidence will be a model option for tuning.

### Tuning round 1 (tune reps 0–1, multi 0–7; 51 rules, 104 listeners, 200 comparisons)
Results are in `data/bench/round2/tune1*` (not in git). The survivors were ranked by the composite
averaged over the eight shortlist variants. Taking each rule's best variant rewards noise in
"liked areas found": with 37 multi-area listeners its intervals are about ±0.07.
- Leaders: top-two Thompson (β 0.5), modes (radius 1, recent 30), and information about the best
  area (radius 0.8–1). Their main gain over random is liked areas found: about 0.65–0.75 against
  0.48 at 200 comparisons.
- BALD has the best accuracy (0.86 of ceiling at 200, against 0.82 for random) but weak area
  coverage.
- Pure EUBO and UCB lose 0.15–0.2 accuracy, because they keep asking about the current favourites.
  They keep their best arm, plus a variant that starts with BALD.
- Spacing 0.6 and kNN-20 shortlists do best on average; draws and spacing 1.0 do worst.

### Tuning round 2 (tune reps 8–10, multi 8–19; 37 rules)
This round has 23 survivors, refinements around the leaders (β 0.4/0.6, temperature, coverage
exploration, a BALD warmup), and mixes of top-two Thompson with modes or information.

### Evidence check (600 cases, run f18aa552; `bench/evidence_check.py`)
The setup:
- 5 families: monotone, peak, multi, null and offpca.
- SNR indices 0 and 3, true lapse 0 to 0.15, and 40, 100 or 200 random-pair comparisons.
- The kernel shape is fixed, and lapse × scale is chosen by each method.
- The reference is importance sampling. Its winner was resolved in 518 of the 600 cases.

| Method | Picks the reference winner | Mean regret (nats) | Picked scale vs reference |
|---|---|---|---|
| EP | 86–98% | ≤ 0.015 | close |
| Hessian Laplace | 30–44% | 0.13–0.40 | about half (0.6 vs 1.0–1.6) |
| Fisher Laplace | 30–58% | 0.30–0.76 | about double (2–3) |

The reference picks a lapse near 0.1 whatever the true lapse is, so the residual misfit looks like lapse to it. Hessian picks about 0.04, and Fisher picks 0.15.

EP costs about 0.03 s per candidate at T = 100 and 0.11 s at T = 200 in Python, against 0.002–0.004 s for Laplace. Whether better evidence improves the search itself is tested in the model-option round.

### Tuning round 2 result (156 listeners)
Scores regressed to the mean. The round-1 leader, tt-b0.5, fell from 0.686 to 0.628. The shift
between rounds has an SD of 0.014, so one round's composite is good to about ±0.01. Pooled over
both rounds, these are the top rules, all within noise of each other:

| Rule | Pooled composite |
|---|---|
| tt-b0.5-e0.15-cov (new) | 0.658 |
| modes-r1-n30 | 0.656 |
| mv-f0.3-b2 | 0.655 |
| mix-bald50-modes50-w40 | 0.654 |
| mi-area-r0.8 | 0.653 |
| tt-b0.5 | 0.651 |

For comparison, BALD (e0.15) scores 0.628 and random 0.609. The mixes and maxvar were the most
stable across rounds; BALD/modes scored 0.653 and then 0.655. kNN-20 and kNN-10 shortlists are
slightly ahead of spacing on average.

### Tuning round 3 (tune reps 20–22, multi 20–31)
The 6 leaders and BALD are each run with four evidence options: Fisher (the pilot), Hessian, EP,
and EP with fitted lapse. Random is the reference. EP with fitted lapse costs about 73 s per
200-comparison session, against about 10 s for Hessian.

### Tuning round 3 result: evidence options (156 listeners)
Mean composite over the 7 rules:

| Evidence | Composite | Accuracy at 200 | Worst family | Cost per 200-comparison session |
|---|---|---|---|---|
| EP, lapse 0.04 | 0.663 | 0.799 | 0.661 | about 23 s |
| EP, fitted lapse | 0.657 | 0.790 | 0.668 | about 73 s |
| Hessian | 0.647 | 0.768 | 0.622 | about 10 s |
| Fisher (pilot) | 0.644 | 0.772 | 0.628 | about 6 s |

EP is best or tied for every rule; averaged over 7 rules, its noise is about ±0.004. Liked areas
found move little (0.545 against 0.53), and honesty is unchanged. The model choice is EP evidence
with a fixed lapse. The best combinations are:
- mv-f0.3-b2 + EP: 0.677
- mix-bald50-modes50-w40 + EP: 0.676
- tt-b0.5-e0.15-cov + EP: 0.671

### Tuning round 4 (tune reps 32–33, multi 32–39)
The top three rules each run on EP with: lapse 0.1, ARD, learn_mix, BMA, PC+raw inputs, and
additive kernels. Results: `data/bench/round2/tune4.jsonl` (GCE half `tune4a`, Colab half
`tune4b`), summary `tune4-summary.json`. Composite is the mean over shortlist variants at 100
and 200 comparisons.

| Model option | mv-f0.3-b2 | mix-bald50-modes50-w40 | tt-b0.5-e0.15-cov | Mean | vs EP |
|---|---|---|---|---|---|
| EP | 0.650 | 0.684 | 0.672 | 0.669 | |
| PC+raw inputs | 0.687 | 0.682 | 0.698 | 0.689 | +0.020 |
| learn_mix | 0.648 | 0.698 | 0.684 | 0.677 | +0.008 |
| ARD | 0.687 | 0.670 | 0.655 | 0.671 | +0.002 |
| BMA | 0.690 | 0.674 | 0.641 | 0.668 | 0.000 |
| additive | 0.655 | 0.685 | 0.659 | 0.666 | −0.003 |
| lapse 0.1 | 0.664 | 0.663 | 0.651 | 0.659 | −0.010 |

Random scored 0.640. The EP baseline for mv-f0.3-b2 fell from 0.677 in round 3 to 0.650 on these
seeds, so single-cell differences of about 0.02 are within noise. Raw inputs are the only option
that helps every rule on average, at no extra cost. Accuracy at 200 rises from 0.81–0.85 to
0.88–0.92, mostly on off-PCA tastes (0.81–0.91 to 1.08–1.14 of the PC ceiling). Liked areas
found (spacing-0.6 coverage) drops with two of the three rules, though: mix 0.58 to 0.47, mv
0.61 to 0.54. learn_mix gives the best coverage (mix rule, 0.75) and halves session time, but it
lowers accuracy on several families for the mix rule. Both carry into the final comparison,
with their combination.

### Final comparison (confirm seeds, budget 400)
`bench/configs/round2-final.json`: the three finalists on EP, each with PC+raw inputs; mix and tt
with learn_mix and with raw+learn_mix; mv on EP and tt with raw inputs, each with `refit_lag` 18,
to measure the browser's delayed refits; and random. All 10 families, 4 noise levels, confirm
reps 0–5, in three Colab shards (`round2-final-{a,b,c}.toml`).

Shard b ran on GCE after a Colab upload failure. Shard a's last two tasks also ran on GCE
(`round2-final-a-tail.toml`), so that shard would finish inside its 4-hour limit. Results:
`data/bench/round2/final.jsonl`, with summaries `final-summary.{json,md}` (reference random) and
`final-vs-mixraw.md` (reference mix+raw). Composite is the mean over shortlist variants at 100,
200 and 400 comparisons; the other columns are at 400.

| Strategy | Composite | Accuracy | Worst family | Liked areas (kNN-20) |
|---|---|---|---|---|
| mix-bald50-modes50-w40+ep-rawmix | 0.768 | 1.011 | 0.863 | 0.74 |
| **mix-bald50-modes50-w40+ep-raw** | **0.765** | **0.994** | **0.867** | **0.74** |
| tt-b0.5-e0.15-cov+ep-rawmix | 0.756 | 0.980 | 0.822 | 0.70 |
| tt-b0.5-e0.15-cov+ep-raw-lag18 | 0.754 | 0.969 | 0.801 | 0.68 |
| tt-b0.5-e0.15-cov+ep-raw | 0.750 | 0.971 | 0.815 | 0.61 |
| mix-bald50-modes50-w40+ep | 0.732 | 0.905 | 0.810 | 0.76 |
| mv-f0.3-b2+ep-raw | 0.729 | 1.000 | 0.815 | 0.58 |
| mix-bald50-modes50-w40+ep-mix | 0.728 | 0.910 | 0.836 | 0.73 |
| tt-b0.5-e0.15-cov+ep | 0.721 | 0.887 | 0.776 | 0.62 |
| tt-b0.5-e0.15-cov+ep-mix | 0.719 | 0.895 | 0.782 | 0.64 |
| mv-f0.3-b2+ep | 0.711 | 0.920 | 0.826 | 0.57 |
| mv-f0.3-b2+ep-lag18 | 0.708 | 0.922 | 0.775 | 0.60 |
| random | 0.676 | 0.916 | 0.796 | 0.44 |

Paired against mix+raw at 400 (216 listeners; 42 with several liked areas; 95% bootstrap):
- mv on EP, the provisional page rule: accuracy −0.075 [−0.095, −0.055], liked areas −0.167
  [−0.273, −0.055], kNN-20 regret +0.051 [+0.030, +0.071].
- tt with raw inputs: accuracy −0.024 [−0.040, −0.008], liked areas −0.134 [−0.211, −0.049].
- mix on PCs only: accuracy −0.089 [−0.110, −0.070], liked areas level.
- random: accuracy −0.078, liked areas −0.304 [−0.423, −0.189], regret +0.081.
- mix with raw+learn_mix: accuracy +0.017 [+0.004, +0.029], kNN-20 regret −0.017
  [−0.034, −0.002], liked areas level. This is the only strategy ahead of mix+raw.

Raw inputs help every rule here too. With the mix rule they keep its liked-areas score, so the
round-4 coverage loss does not apply to it. A refit lag of 18 has no measurable cost: −0.003
composite for mv and +0.004 for tt+raw, and accuracy is level within the intervals.

**Decision.** The listener uses `mix-bald50-modes50-w40+ep-raw` with refit lag 18. Its ranking
panel and share link show the plain top 10 by posterior mean. For this rule at 400 the plain list
scores the same as kNN-20 (composite 0.877 vs 0.875). It is level with the best on worst family and liked areas, and it is ported. The
small gain from learn_mix needs its continuous refit stage ported first; that is the next
browser step.

### Delayed refit application

Set `model_options.refit_lag` in a benchmark strategy config. The benchmark defaults to zero
and reports `refit_applications` with the source and application counts. The browser worker
accepts the same setting or `options.refitLag` at initialization and defaults to 18 for the
chosen EP model. Counts include only comparisons that feed the model.

A refit scores the comparison prefix at its scheduled count R. The model applies it at R plus
the lag, even if a later refit has already started. Every result applies in order. With a positive
lag the posterior starts from zero on application and fits every comparison available at that
count. Its reported evidence is Fisher evidence on those comparisons. A separate browser worker scores the grid, so
pair queries and appends continue until an application count is reached. If the result is late,
that revision and its queued queries wait. Restoring a history reproduces its pending results
and application counts, so restoring past an application count may also wait. Because each
lagged application rebuilds the posterior from zero, a restore scores only the last refit applied
by then and the refits still pending. Earlier refits are skipped, and their diagnostics are left
out of `refitApplications` and `evidenceFallbacks`. With the real pool and simulated votes
(`scripts/time_restore.mjs`), the posterior is identical to a vote-by-vote replay. At 405 votes
the restore waits only for the 350-comparison refit, about 30 s; the 400 refit runs in the
background. Without the skip it would replay every refit.

On the 857-voice pool with simulated comparisons, Node timed fixed-lapse EP refits at 0.172 s
(50 comparisons), 0.775 s (100), 5.567 s (200) and 45.521 s (400). A lag of 18 allows 144–270 s
at the owner's 8–15 s per vote and covers the earlier reported upper end of about 130 s at
400 comparisons. Lagged search quality is still to be measured on the benchmark scorecard.

### learn_mix in the browser, with refit lag
learn_mix (pc10+raw, EP, fixed lapse) is ported to `web/gp.mjs`. Its projected L-BFGS stage
matches Python: optimum within 2.8e-14 and posterior means within 3e-13 on the real pool. Refit
lag is now allowed with learn_mix in both languages. `bench/configs/round2-rawmix-lag.toml`
ran `mix-bald50-modes50-w40+ep-rawmix-lag18` on the same confirm seeds as the final comparison.
Results are in `data/bench/round2/rawmix-lag.jsonl` and `rawmix-lag-summary.{json,md}`.

| Strategy | Composite | Accuracy | Worst family | Liked areas (spacing-0.6) |
|---|---|---|---|---|
| mix-bald50-modes50-w40+ep-rawmix-lag18 | 0.771 | 1.014 | 0.882 | 0.748 |
| mix-bald50-modes50-w40+ep-rawmix | 0.768 | 1.011 | 0.863 | 0.735 |
| mix-bald50-modes50-w40+ep-raw | 0.765 | 0.994 | 0.867 | 0.732 |

Paired against mix+raw at 400, rawmix with lag 18 has accuracy +0.020 [+0.008, +0.032] and kNN-20
regret −0.016 [−0.030, −0.002]. Liked areas are level (kNN-20 −0.006 [−0.110, +0.101]), and the
worst family is +0.015. The lag costs nothing measurable.

**Decision.** The listener now uses `mix-bald50-modes50-w40+ep-rawmix`. The worker gives it the
default refit lag of 18, so it runs as the lag-18 entry above. Restores take about as long as with
the raw grid rule (8.8 s at 205 votes, 86 s at 405 in Node, including the pending refit, which the
page runs in the background). Each learned-mix search warm-starts from the previous one, so a
restore replays them all, but each is cheaper than a grid search.

## Round 3 setup: multi-scale Matern (2026-12-14, Python only, not launched)

`Model(..., scales="multi")` splits the Matern part into a component at the selected length L and
one at L / `scale_ratio` (`"multi3"` adds L / ratio²). `hyper["fine"]` is the fraction of the Matern
part at the short length. The grid profiles it jointly with L over (0.05, 0.2, 0.4), and learn_mix
frees it as one more share logit with the usual prior. `scales="single"` (default) is bit-identical
to the previous model: 4 option sets × 105 votes on the real pool, and the pilot regression.

Local check (tune reps 90–93, all families, which the round-3 grid skips; budget 100; 160
listeners; reference the page model; before the pair re-profile below). These are paired
differences with 95% bootstrap intervals:

| Variant | Accuracy (Spearman) | Shortlist regret | Liked areas (kNN-20) | Fine fraction, median |
|---|---|---|---|---|
| ratio 3, both blocks | +0.005 [−0.008, +0.019] | +0.006 | −0.099 [−0.224, +0.019] | 0.05 |
| ratio 3, raw block only | +0.004 [−0.012, +0.020] | −0.007 | −0.087 [−0.234, +0.058] | 0.05 |
| ratio 6, both blocks | +0.009 [−0.007, +0.025] | +0.002 | −0.038 [−0.141, +0.067] | 0.05 |

On multi and idiosyncratic alone (32 listeners), liked areas fall by 0.14–0.19, and the intervals
exclude zero. This is the risk to check at 200.

**Pair re-profile (review fix).** The first version picked (length, fine) once, before nugget,
split and scale moved, and the continuous stage cannot change the length. So EP could end on a pair
that scored worse at the final settings. On the test pool with page-model options, it kept (0.35,
0.40) at 10 votes (EP −6.916) where (1.4, 0.05) scored −6.901 at the same settings. Now, after
nugget, split and scale, the pair is profiled again at those settings, and the rest again if it
moved, up to 3 rounds. The stage always ends on a pair profile, so the pair handed on is the best of
its 9 at the final settings (`test_multiscale_grid_hands_on_the_best_length_and_fine_pair`).
`scale_ratio` is limited to (1, 100]. The budget-100 numbers above predate this fix.

Cost of one refit search (page-model options, real pool, select only as with the lag; a shared busy
machine, so ±20%; in brackets, EP evaluations):

| T | Single scale | Multi r3, before | Multi r3, now | Multi r6, before | Multi r6, now | Multi3 r3, before | Multi3 r3, now |
|---|---|---|---|---|---|---|---|
| 100 | 1.0 s (11) | 1.6 s (17) | 2.4 s (25) | 1.3 s (17) | 2.0 s (25) | 1.4 s (19) | 2.5 s (27) |
| 200 | 2.4 s (11) | 3.8 s (17) | 8.6 s (38) | 4.3 s (17) | 6.9 s (25) | 5.7 s (19) | 10.4 s (35) |
| 400 | 15.7 s (11) | 22.1 s (17) | 39.4 s (31) | 23.4 s (17) | 32.0 s (25) | 24.0 s (19) | 50.7 s (35) |

When the pair holds, the re-profile costs 8 more EP fits. When it moves, the rest is profiled again
too. In the four cases where it moved here (ratio 3 and multi3 at T = 200 and 400), it moved from
(0.7, 0.05) to (1.4, 0.40): a long kernel with a large short share. That is the long-plus-short
kernel the first version could not reach. On this vote stream ratio 6 stayed at (0.7, 0.05).

Whole sessions at budget 200, re-timed after the fix on a c3-standard-8 spot VM (8 workers, 20
sessions each, families of the largest task): page model 10.7 s, ratio 3 17.6 s, ratio 6 17.3 s,
ratio 3 raw only 17.4 s. The largest task (1,280 sessions) then takes about 42 min there. The
page model ran 1.7× slower on the local machine (18 s); Colab high-mem has not been timed against
the VM. At the local speed the task takes about 70 min, and at 2× about 85 min. Both fit inside the
4 h burst timeout.

**Fixed-vote replay.** `python -m bench.replay_scales` runs one page-model session per listener.
Each model then gets one cold refit on exactly those votes, with no lag, so the kernel is compared
without changing which pairs were asked. On 16 multi listeners (tune reps 90–93, all 4 noise levels,
budget 200, after the fix), the three variants matched the page model:
- kNN-20 liked areas were identical for every listener (0.552 for all four models).
- The spaced shortlist lost one area in one listener (−0.016).
- Spearman changed by −0.0005 (ratio 3) and −0.002 (ratio 6), within ±0.03 per listener.
- Calibration by distance to the compared voices was the same to within 0.002 bits of excess log
  loss in every bin. The multi models were slightly more confident far from compared voices
  (|p − 0.5| 0.072 vs 0.070 beyond 0.6 median distances), against 0.199 for the listener, and not
  less confident.

The fine share stayed at the 0.05 floor in most listeners; it went above 0.3 in 3 of 16 for ratio 3
and 4 of 16 for ratio 6. So the kernel alone does not drop liked areas on these votes. If round 3
still shows the budget-100 loss, it comes from the pairs the multi models ask for (modes and BALD
read the posterior), not from how they rank voices given the same votes. Small sample: 16
listeners, one family.

**Config.** `bench/configs/round3-multiscale-tune.{json,toml}` holds the page model plus ratio 3,
ratio 6, and ratio 3 on the raw block only. It covers tune reps 40–71 for nine families, and for
multi 40–89 and 94–171 (128 reps, 4× oversampled), in 6 tasks. It skips 90–93, which the local check
above used for these variants, and 0–39, which tuning rounds 1–4 used. Summarize it with
`python -m bench.summarize … --reference mix-bald50-modes50-w40+ep-rawmix-lag18`; the default
reference, `random`, is not in this grid, so the default gives no paired differences.

**Reps in the round-3 grids.** `round3-topk-tune` uses tune reps 41–47 (multi 41–54).
`round3-multiscale-tune` uses 40–71 (multi 40–89, 94–171). Their shared listeners (41–47, multi
41–54) pair across the two grids through the page model, which both run.

### Held-out wild tastes: partial check, then algorithm work paused (2026-12-14)
Only the first of the holdout-check runs finished (task t0000-t0001: wild-gp and wild-net, holdout
reps 0-1, all 4 SNR, budget 400; 16 listeners per family and strategy). Rows are in
`data/bench/round3/holdout-partial.jsonl`. The page rule against random, at 200 / 400 comparisons:

| Family | Rank corr. page / random | Shortlist regret page / random | Liked areas page / random (true top 10) |
|---|---|---|---|
| wild-gp | 0.45 / 0.38, 0.54 / 0.46 | 0.140 / 0.266, 0.109 / 0.260 | 0.57 / 0.28, 0.72 / 0.29 (0.92-0.98) |
| wild-net | 0.63 / 0.56, 0.72 / 0.61 | 0.087 / 0.158, 0.058 / 0.168 | 0.52 / 0.33, 0.62 / 0.34 (0.81-0.92) |

On tastes it was never tuned on, the page rule keeps a clear lead over random, about halving
regret and roughly doubling liked areas found, as on the designed families. Small sample; wild-tree
and wild-mix were not run.

The owner then paused algorithm work to free the Colab queue: the rest of the holdout check and
the round-3 top-k and multi-scale tune grids were cancelled before running. Their code and grids
stay in the repo (`bench/configs/holdout-check.toml`, `round3-topk-tune.*`,
`round3-multiscale-tune.*`). Next focus: richer voice features (speaker embeddings), see
`docs/research/embeddings.md` when written.
