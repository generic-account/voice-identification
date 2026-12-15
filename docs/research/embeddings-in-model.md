# Speaker embeddings in the preference model

Question: should the page's preference model read the cleaned PCA only, ECAPA speaker
embeddings only, or both? Source audio is CLAC (Haulcy & Glass, 2021), licensed CC BY-SA 4.0.
All numbers below are aggregates over simulated listeners.

## Design

Every variant used the live page rule `mix-bald50-modes50-w40+ep-rawmix-lag18`: BALD warm-up
for 40 comparisons, then half BALD and half modes, epsilon 0.15, EP evidence, learn_mix and
refit lag 18. Only the model inputs differed
([config](../../bench/configs/embeddings-in-model.json)):

| Variant | Inputs |
| --- | --- |
| current | `pc10+raw`: 10 cleaned PCs plus the 78 non-loudness measurements (the live model) |
| pca | `pc10` |
| emb | `emb`: ECAPA components 1–10 from `voices-emb.json` (NAP-cleaned, standardized) |
| pc10+raw+emb | the current two blocks plus the ECAPA block |

The three-block variant learns its block weights the way learn_mix already learns the PC/raw
split. The weights are softmax log-weights fitted by evidence, with the same prior (SD 1) and the
same ±4 bounds as the other shares. The grid stage profiles equal weights (1/3 each) and then
each block at three times each other block's weight (0.6/0.2/0.2). This is the three-block
analogue of the two-block split grid of 0.25, 0.5 and 0.75. With two blocks the code path is
unchanged, and the existing bit-for-bit model tests still pass. The pair rules and shortlists
use the acoustic PCs for their geometry in every variant, as the page does.

**Taste sources.** Tastes built only from acoustic features cannot reward ECAPA, so each
listener family was generated from three feature sets (`bench.voices.taste_pool`,
`bench.run --taste-features`):

- **acoustic**: today's generator, using the PCs and the measurements. It measures the cost of
  adding ECAPA.
- **emb**: ECAPA 1–10 in place of the PCs and ECAPA 1–20 in place of the measurements.
  - The "outside the PCA" residual is what ECAPA 1–10 miss, which means components 11–20.
  - The shared family's common pitch-and-formant taste is replaced by its least-squares
    projection on ECAPA 1–20.
  - It measures the gain.
- **mixed**: PCA 1–5 plus ECAPA 1–5 in place of the PCs, with the ECAPA half scaled to the PCA
  half's total variance. The measurements plus ECAPA 1–20 stand in for the measurements.
  Taste then depends partly on each.

Every family, including the held-out wild families, is defined on all three sources. The ECAPA
block the model reads is components 1–10, so tastes on components 11–20 are partly out of
reach for it, just as acoustic tastes are partly out of reach for `pc10`.

**Listeners.**
- Standard: all 10 families, choice SNR 0.5 and 1.4 (indices 0 and 2), fresh tune reps
  300–302. That gives 60 listeners per taste source and 54 with a real preference.
- Held-out confirmation: the wild families on acoustic and mixed tastes, holdout reps 300–301,
  16 listeners per source.
- Nothing was tuned on any of these.
- Within a taste source, all four variants met the same listeners and the same answer streams.
- Budget 400; the tables show the 200 and 400 checkpoints.
- 848 sessions in total, run in 2.2 hours on one high-memory Colab worker
  ([sweep](../../bench/configs/embeddings-in-model.toml)).

**Metrics.**
- Accuracy divides Spearman by one ceiling per listener. That ceiling is a cross-validated
  kernel ridge over the features that listener's taste was drawn from, so all four variants
  share a denominator.
- Families are averaged equally.
- Liked areas found is the share of a multi-area listener's true areas that appear in the
  shortlist, shown for the plain top 10 and the kNN-20 shortlist. Only 10 standard listeners
  per source, and 16 held-out listeners, have several areas, so these intervals are wide.
- Worst family is the lowest family-mean accuracy.
- Null overconfidence is mean |p − 0.5| for listeners with no preference.
- Paired changes are against `current`, with 95% bootstrap intervals that resample paired
  listeners within families.

Tables: `python -m bench.embeddings_report data/bench/embeddings-in-model`. Raw rows are in
`data/bench/embeddings-in-model/` (git-ignored).

### How much of each taste each block can reach

Mean ceilings over the real standard families: kernel ridge with the true utility, by feature set.

| Taste source | Own features | Acoustic pc10+raw | pc10 | ECAPA 1–10 |
| --- | --- | --- | --- | --- |
| acoustic | 0.874 | 0.874 | 0.749 | 0.200 |
| emb | 0.902 | 0.305 | 0.216 | 0.684 |
| mixed | 0.833 | 0.695 | 0.590 | 0.416 |

The acoustic features and ECAPA largely cover different directions. ECAPA 1–10 reach only 0.20
of an acoustic taste, and the acoustic features reach only 0.31 of an ECAPA taste.

## Results: standard families

### Acoustic tastes (the cost)

| Variant | Trials | Spearman | Accuracy | Top-10 areas | kNN-20 areas | kNN-20 regret | Worst family | Null overconf. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current | 200 | 0.657 | 0.741 | 0.542 | 0.611 | 0.124 | multi 0.621 | 0.055 |
| pca | 200 | 0.612 | 0.690 | 0.593 | 0.593 | 0.147 | offpca 0.427 | 0.058 |
| emb | 200 | 0.229 | 0.263 | 0.491 | 0.491 | 0.233 | peak 0.225 | 0.064 |
| pc10+raw+emb | 200 | 0.605 | 0.678 | 0.620 | 0.731 | 0.171 | multi 0.487 | 0.063 |
| current | 400 | 0.726 | 0.824 | 0.690 | 0.745 | 0.089 | multi 0.701 | 0.065 |
| pca | 400 | 0.652 | 0.743 | 0.787 | 0.648 | 0.097 | offpca 0.526 | 0.060 |
| emb | 400 | 0.299 | 0.347 | 0.616 | 0.616 | 0.181 | peak 0.291 | 0.066 |
| pc10+raw+emb | 400 | 0.695 | 0.786 | 0.792 | 0.875 | 0.104 | interaction 0.632 | 0.066 |

| Change vs current | Trials | Spearman | Accuracy | Top-10 areas | kNN-20 areas | kNN-20 regret | Worst family | Null overconf. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pca | 200 | −0.045 [−0.061, −0.029] | −0.050 [−0.070, −0.031] | +0.051 [−0.065, +0.167] | −0.019 [−0.111, +0.074] | +0.023 [−0.021, +0.067] | −0.194 [−0.248, −0.029] | +0.004 [−0.005, +0.013] |
| emb | 200 | −0.428 [−0.459, −0.396] | −0.478 [−0.511, −0.443] | −0.051 [−0.264, +0.167] | −0.120 [−0.333, +0.102] | +0.109 [+0.058, +0.160] | −0.397 [−0.483, −0.238] | +0.009 [+0.003, +0.015] |
| pc10+raw+emb | 200 | −0.052 [−0.068, −0.034] | −0.062 [−0.083, −0.040] | +0.079 [−0.139, +0.292] | +0.120 [+0.028, +0.231] | +0.047 [+0.004, +0.092] | −0.134 [−0.223, −0.010] | +0.009 [−0.003, +0.017] |
| pca | 400 | −0.073 [−0.092, −0.056] | −0.081 [−0.104, −0.059] | +0.097 [−0.042, +0.250] | −0.097 [−0.222, +0.028] | +0.008 [−0.021, +0.039] | −0.175 [−0.308, −0.034] | −0.005 [−0.016, +0.010] |
| emb | 400 | −0.427 [−0.457, −0.398] | −0.477 [−0.507, −0.449] | −0.074 [−0.185, +0.037] | −0.130 [−0.250, +0.000] | +0.093 [+0.043, +0.141] | −0.410 [−0.503, −0.258] | +0.001 [−0.009, +0.012] |
| pc10+raw+emb | 400 | −0.031 [−0.046, −0.015] | −0.038 [−0.058, −0.019] | +0.102 [−0.056, +0.259] | +0.130 [−0.083, +0.334] | +0.015 [−0.015, +0.046] | −0.069 [−0.121, +0.048] | +0.001 [−0.013, +0.019] |

### ECAPA tastes (the gain)

| Variant | Trials | Spearman | Accuracy | Top-10 areas | kNN-20 areas | kNN-20 regret | Worst family | Null overconf. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current | 200 | 0.245 | 0.279 | 0.690 | 0.745 | 0.208 | interaction 0.193 | 0.050 |
| pca | 200 | 0.237 | 0.270 | 0.662 | 0.644 | 0.230 | interaction 0.188 | 0.053 |
| emb | 200 | 0.539 | 0.598 | 0.574 | 0.532 | 0.128 | interaction 0.451 | 0.059 |
| pc10+raw+emb | 200 | 0.514 | 0.567 | 0.468 | 0.468 | 0.148 | multi 0.396 | 0.069 |
| current | 400 | 0.332 | 0.378 | 0.773 | 0.773 | 0.140 | peak 0.302 | 0.058 |
| pca | 400 | 0.308 | 0.351 | 0.657 | 0.574 | 0.174 | interaction 0.264 | 0.064 |
| emb | 400 | 0.594 | 0.665 | 0.602 | 0.602 | 0.106 | offpca 0.489 | 0.064 |
| pc10+raw+emb | 400 | 0.590 | 0.658 | 0.676 | 0.718 | 0.103 | offpca 0.522 | 0.066 |

| Change vs current | Trials | Spearman | Accuracy | Top-10 areas | kNN-20 areas | kNN-20 regret | Worst family | Null overconf. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pca | 200 | −0.008 [−0.023, +0.008] | −0.009 [−0.027, +0.010] | −0.028 [−0.250, +0.194] | −0.102 [−0.380, +0.185] | +0.022 [−0.021, +0.067] | −0.004 [−0.063, +0.031] | +0.003 [−0.011, +0.018] |
| emb | 200 | +0.294 [+0.243, +0.351] | +0.319 [+0.265, +0.378] | −0.116 [−0.213, −0.019] | −0.213 [−0.407, −0.019] | −0.080 [−0.122, −0.038] | +0.258 [+0.038, +0.312] | +0.009 [−0.001, +0.021] |
| pc10+raw+emb | 200 | +0.269 [+0.219, +0.324] | +0.289 [+0.235, +0.345] | −0.222 [−0.278, −0.167] | −0.278 [−0.389, −0.167] | −0.060 [−0.109, −0.012] | +0.203 [+0.009, +0.268] | +0.019 [−0.002, +0.053] |
| pca | 400 | −0.024 [−0.039, −0.009] | −0.026 [−0.043, −0.010] | −0.116 [−0.315, +0.093] | −0.199 [−0.319, −0.074] | +0.035 [−0.009, +0.079] | −0.038 [−0.086, +0.024] | +0.007 [−0.008, +0.022] |
| emb | 400 | +0.262 [+0.217, +0.311] | +0.288 [+0.240, +0.339] | −0.171 [−0.435, +0.093] | −0.171 [−0.435, +0.093] | −0.033 [−0.071, +0.005] | +0.187 [+0.078, +0.280] | +0.007 [−0.004, +0.017] |
| pc10+raw+emb | 400 | +0.258 [+0.211, +0.308] | +0.281 [+0.234, +0.331] | −0.097 [−0.292, +0.111] | −0.056 [−0.278, +0.167] | −0.037 [−0.071, −0.004] | +0.220 [+0.063, +0.294] | +0.008 [−0.000, +0.019] |

### Mixed tastes

| Variant | Trials | Spearman | Accuracy | Top-10 areas | kNN-20 areas | kNN-20 regret | Worst family | Null overconf. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current | 200 | 0.540 | 0.650 | 0.398 | 0.440 | 0.135 | ridge 0.510 | 0.052 |
| pca | 200 | 0.492 | 0.589 | 0.551 | 0.495 | 0.126 | ridge 0.424 | 0.050 |
| emb | 200 | 0.366 | 0.444 | 0.593 | 0.620 | 0.240 | offpca 0.334 | 0.054 |
| pc10+raw+emb | 200 | 0.615 | 0.727 | 0.537 | 0.509 | 0.100 | multi 0.526 | 0.060 |
| current | 400 | 0.596 | 0.728 | 0.593 | 0.537 | 0.107 | ridge 0.578 | 0.069 |
| pca | 400 | 0.541 | 0.661 | 0.468 | 0.523 | 0.102 | ridge 0.505 | 0.063 |
| emb | 400 | 0.438 | 0.539 | 0.704 | 0.704 | 0.185 | shared 0.453 | 0.055 |
| pc10+raw+emb | 400 | 0.666 | 0.801 | 0.412 | 0.523 | 0.086 | peak 0.687 | 0.069 |

| Change vs current | Trials | Spearman | Accuracy | Top-10 areas | kNN-20 areas | kNN-20 regret | Worst family | Null overconf. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pca | 200 | −0.048 [−0.069, −0.029] | −0.061 [−0.089, −0.035] | +0.153 [−0.083, +0.389] | +0.056 [−0.111, +0.222] | −0.010 [−0.044, +0.026] | −0.087 [−0.237, −0.004] | −0.002 [−0.013, +0.010] |
| emb | 200 | −0.174 [−0.238, −0.108] | −0.206 [−0.278, −0.130] | +0.194 [+0.028, +0.389] | +0.181 [−0.028, +0.389] | +0.105 [+0.052, +0.157] | −0.176 [−0.342, −0.084] | +0.002 [−0.010, +0.013] |
| pc10+raw+emb | 200 | +0.076 [+0.039, +0.113] | +0.077 [+0.030, +0.125] | +0.139 [+0.028, +0.278] | +0.069 [−0.111, +0.250] | −0.035 [−0.063, −0.006] | +0.016 [−0.116, +0.182] | +0.008 [+0.001, +0.020] |
| pca | 400 | −0.055 [−0.075, −0.036] | −0.068 [−0.093, −0.044] | −0.125 [−0.222, −0.028] | −0.014 [−0.167, +0.153] | −0.005 [−0.031, +0.020] | −0.072 [−0.215, +0.030] | −0.006 [−0.020, +0.008] |
| emb | 400 | −0.158 [−0.216, −0.099] | −0.189 [−0.254, −0.121] | +0.111 [+0.028, +0.222] | +0.167 [+0.111, +0.222] | +0.078 [+0.035, +0.122] | −0.124 [−0.324, −0.029] | −0.014 [−0.021, −0.005] |
| pc10+raw+emb | 400 | +0.069 [+0.037, +0.101] | +0.072 [+0.033, +0.111] | −0.181 [−0.306, −0.056] | −0.014 [−0.125, +0.083] | −0.021 [−0.048, +0.008] | +0.109 [−0.021, +0.223] | −0.000 [−0.013, +0.012] |

### By choice SNR (pc10+raw+emb vs current, standard families)

| Taste source | SNR | Spearman, 200 | Spearman, 400 | kNN-20 areas, 400 |
| --- | --- | --- | --- | --- |
| acoustic | 0.5 | −0.061 [−0.084, −0.037] | −0.049 [−0.072, −0.024] | +0.037 [−0.167, +0.278] |
| acoustic | 1.4 | −0.043 [−0.061, −0.026] | −0.013 [−0.026, +0.001] | +0.222 [+0.167, +0.333] |
| emb | 0.5 | +0.271 [+0.214, +0.330] | +0.291 [+0.239, +0.343] | +0.222 [+0.167, +0.333] |
| emb | 1.4 | +0.268 [+0.199, +0.337] | +0.226 [+0.162, +0.288] | −0.333 [−0.444, −0.278] |
| mixed | 0.5 | +0.025 [−0.005, +0.059] | +0.027 [+0.002, +0.054] | −0.139 [−0.250, −0.083] |
| mixed | 1.4 | +0.126 [+0.070, +0.182] | +0.112 [+0.065, +0.160] | +0.111 [+0.000, +0.167] |

The cost on acoustic tastes is largest with noisy answers (SNR 0.5). Most of the gain on mixed
tastes comes with cleaner answers (SNR 1.4). Each liked-area cell rests on about five
listeners.

## Results: held-out wild families (confirmation)

| Taste | Change vs current | Trials | Spearman | Accuracy | Top-10 areas | kNN-20 areas | kNN-20 regret | Worst family |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| acoustic | pca | 200 | −0.093 [−0.129, −0.055] | −0.120 [−0.175, −0.065] | +0.000 [−0.125, +0.125] | −0.016 [−0.094, +0.062] | +0.064 [+0.006, +0.131] | −0.240 [−0.316, −0.114] |
| acoustic | emb | 200 | −0.299 [−0.345, −0.244] | −0.436 [−0.492, −0.378] | −0.188 [−0.328, −0.047] | −0.188 [−0.312, −0.047] | +0.111 [−0.017, +0.227] | −0.443 [−0.588, −0.289] |
| acoustic | pc10+raw+emb | 200 | −0.030 [−0.057, −0.005] | −0.035 [−0.082, +0.009] | −0.016 [−0.125, +0.078] | −0.031 [−0.141, +0.078] | +0.077 [+0.037, +0.116] | −0.089 [−0.183, −0.021] |
| acoustic | pca | 400 | −0.098 [−0.124, −0.072] | −0.125 [−0.152, −0.097] | −0.016 [−0.141, +0.109] | −0.047 [−0.172, +0.078] | +0.030 [−0.020, +0.079] | −0.289 [−0.362, −0.177] |
| acoustic | emb | 400 | −0.275 [−0.312, −0.239] | −0.402 [−0.441, −0.367] | −0.109 [−0.250, +0.031] | −0.141 [−0.266, +0.000] | +0.035 [−0.065, +0.126] | −0.444 [−0.600, −0.366] |
| acoustic | pc10+raw+emb | 400 | −0.024 [−0.049, −0.002] | −0.035 [−0.076, +0.004] | +0.031 [−0.031, +0.109] | +0.062 [−0.016, +0.156] | +0.019 [−0.019, +0.062] | −0.076 [−0.156, +0.015] |
| mixed | pca | 200 | −0.091 [−0.122, −0.058] | −0.129 [−0.177, −0.080] | −0.036 [−0.214, +0.125] | −0.021 [−0.203, +0.151] | +0.010 [−0.049, +0.072] | −0.129 [−0.209, +0.014] |
| mixed | emb | 200 | −0.182 [−0.268, −0.089] | −0.266 [−0.378, −0.139] | +0.000 [−0.188, +0.188] | +0.016 [−0.172, +0.203] | +0.122 [+0.053, +0.195] | −0.297 [−0.428, −0.075] |
| mixed | pc10+raw+emb | 200 | +0.001 [−0.035, +0.039] | −0.003 [−0.058, +0.053] | −0.031 [−0.188, +0.125] | −0.005 [−0.198, +0.188] | +0.047 [−0.016, +0.110] | +0.056 [−0.062, +0.202] |
| mixed | pca | 400 | −0.079 [−0.105, −0.049] | −0.116 [−0.149, −0.078] | −0.068 [−0.297, +0.156] | −0.021 [−0.255, +0.219] | +0.035 [−0.020, +0.092] | −0.116 [−0.199, +0.001] |
| mixed | emb | 400 | −0.167 [−0.233, −0.093] | −0.243 [−0.329, −0.148] | −0.068 [−0.260, +0.125] | −0.036 [−0.260, +0.188] | +0.072 [+0.002, +0.144] | −0.292 [−0.420, −0.073] |
| mixed | pc10+raw+emb | 400 | +0.010 [−0.015, +0.038] | +0.014 [−0.024, +0.056] | −0.141 [−0.297, −0.016] | −0.031 [−0.141, +0.062] | +0.065 [+0.001, +0.133] | +0.058 [−0.023, +0.175] |

Levels for `current` at 400: accuracy 0.875 on acoustic and 0.822 on mixed wild tastes. Worst
family is wild-net at 0.796 on acoustic and wild-mix at 0.692 on mixed. kNN-20 liked areas
are 0.484 and 0.490.

## Learned ECAPA weight (pc10+raw+emb)

Block weights are means over sessions (PC, raw, ECAPA). The weights at the start, and on the
null family, sit near the prior.

| Taste source | Slice | Trials | PC | raw | ECAPA mean | ECAPA median | ECAPA < 0.1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| acoustic | standard | 200 | 0.431 | 0.361 | 0.208 | 0.182 | 18% |
| acoustic | standard | 400 | 0.401 | 0.448 | 0.151 | 0.106 | 47% |
| acoustic | held-out | 400 | 0.253 | 0.588 | 0.159 | 0.111 | 38% |
| emb | standard | 200 | 0.180 | 0.186 | 0.634 | 0.673 | 0% |
| emb | standard | 400 | 0.144 | 0.161 | 0.695 | 0.729 | 0% |
| mixed | standard | 200 | 0.321 | 0.350 | 0.330 | 0.200 | 2% |
| mixed | standard | 400 | 0.350 | 0.344 | 0.306 | 0.200 | 12% |
| mixed | held-out | 400 | 0.309 | 0.480 | 0.212 | 0.183 | 12% |

The votes do steer the weight. On ECAPA tastes it rises to about 0.7. On acoustic tastes it
falls by 400 comparisons, but slowly:
- The family means at 400 run from 0.06 (monotone) to 0.19 (idiosyncratic, ridge).
- On the null family it stays at 0.29.

At 200 comparisons a fifth of the prior variance still sits on a block that the taste does not
use. That matches the accuracy cost at 200, which is about twice the cost at 400.

## Recommendation

**Keep `current` (pc10+raw) on the live page. Do not adopt any of the three alternatives
as they stand.**

- **pca only** is worse than current on every taste source.
  - Accuracy changes by −0.03 to −0.13, with every interval below zero except ECAPA tastes at
    200.
  - On acoustic tastes the worst family falls by 0.18–0.19 (offpca), and on acoustic wild
    tastes by 0.24–0.29.
  - It gains no liked areas that hold up across checkpoints.
- **emb only** wins on pure ECAPA tastes but loses badly everywhere else.
  - On acoustic tastes accuracy changes by −0.48 and the worst family by about −0.40.
  - It loses liked areas on pure ECAPA tastes at 200: −0.21 kNN-20.
- **pc10+raw+emb** is the only real candidate. The gain is large where tastes live partly in
  ECAPA:
  - ECAPA tastes: accuracy +0.28 to +0.29 and worst family +0.20 to +0.22, with all intervals
    above zero.
  - Mixed tastes: accuracy +0.07 to +0.08.

  It does not yet pass the AGENTS.md test, for three reasons:
  1. **The cost on acoustic tastes is not small enough.**
     - Accuracy changes by −0.062 [−0.083, −0.040] at 200 and −0.038 [−0.058, −0.019] at
       400.
     - The worst family drops by 0.134 [−0.223, −0.010] at 200, with multi falling from 0.62
       to 0.49.
     - On held-out acoustic wild tastes the worst family drops by 0.089 [−0.183, −0.021] at
       200 and kNN-20 regret rises by +0.077 [+0.037, +0.116].
     - Those costs fall at the point where the owner is most likely to be, between 100 and 200
       votes.
  2. **Liked areas do not consistently improve.**
     - On acoustic tastes, kNN-20 areas rise by +0.12 at 200 (interval above zero) and +0.13
       at 400 (interval spanning zero).
     - On ECAPA tastes, the tastes the block exists for, areas *fall* at 200: −0.28 kNN-20
       and −0.22 top-10.
     - On mixed tastes, plain top-10 areas fall by 0.18 at 400, and by 0.14 on mixed wild
       tastes.
     - Each of these rests on 10 to 16 multi-area listeners. They are not a reason in
       either direction, but there is no liked-area gain to justify the cost.
  3. **The held-out mixed confirmation shows no accuracy gain**: +0.014 [−0.024, +0.056] at
     400. The mixed-taste gain on standard families did not carry over to the wild families.

The block weight does learn which space the votes live in. This variant should not be
discarded. The owner's rule is to tune a family before discarding it, so the next step is a
tuning round on the three-block model. Candidates:
- a lower starting ECAPA weight, or a grid point where ECAPA is nearly off;
- a stronger pull of the block weights toward the evidence;
- ECAPA in the shortlist and modes geometry.

That round would run on tune seeds, judged first on acoustic worst family and liked areas, and
be confirmed on fresh seeds and the held-out families.

Some of the liked-area losses on ECAPA tastes may come from the shortlist and modes rule. In
every variant both use acoustic PC neighbourhoods, while an ECAPA-taste posterior is smooth in
ECAPA space. This was not tested here.

## What the simulation cannot tell us

These runs show what each model would do **if** the owner's taste lived in acoustic features,
in ECAPA, or in both. They cannot say where the owner's real taste lives:
- The emb and mixed sources are constructions: ECAPA directions are put into the taste by
  design. A speaker-verification embedding is built to tell speakers apart. It does not follow
  that the differences it encodes are ones a listener cares about.
- The two feature sets overlap little (the ceilings above), so the answer matters. A model
  without ECAPA cannot follow an ECAPA taste, and a model that leans on ECAPA pays on an
  acoustic taste.

The owner's own votes are the only evidence on that question. One way to look:
- With about 100 or more votes, compare held-out choice prediction for pc10+raw and
  pc10+raw+emb on the real session.
- Look at the ECAPA weight that learn_mix fits to it.

Doing this needs no change to the page.

The usual benchmark caveats apply:
- the simulated noise, lapse and drift settings;
- 60 standard listeners per taste source;
- the PCA and ECAPA block sizes fixed at 10 components.

## First check on the owner's real votes (2026-12-15)

84 decisive votes, the live GP (EP evidence, learn_mix), 5-fold cross-validation repeated 10 times
(`scripts/cv_owner_votes.py`). Change is held-out log loss against `current`, with a bootstrap
interval over folds; folds from different repeats overlap, so the interval is optimistic.

| Inputs | Held-out accuracy | Log loss | Change vs current |
| --- | --- | --- | --- |
| current (pc10+raw) | 0.639 | 0.655 | — |
| pc10+raw+emb | 0.655 | 0.638 | −0.017 [−0.036, +0.001] |
| pc10 | 0.598 | 0.686 | +0.031 [+0.001, +0.053] |
| emb | 0.463 | 0.700 | +0.044 [+0.007, +0.075] |

Chance is 0.500 accuracy and 0.693 log loss. Fitted on all 84 votes, the three-block weights sit
at PC 0.2, raw 0.6, ECAPA 0.2 (a grid point), and the current model's PC share is 0.25. ECAPA alone
predicts nothing; adding it to the current blend is at best a small gain that 84 votes cannot
confirm. The measurements block carries most of the weight in both models. These votes were made
before clip loudness was normalized.
