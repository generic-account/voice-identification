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
