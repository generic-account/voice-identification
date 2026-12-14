# Recording-cleaned acoustic features

The companion catalog contains the same 857 CLAC voices as the live catalog. Source audio is CLAC (Haulcy & Glass, 2021), licensed CC BY-SA 4.0.

The fit uses the existing 556 Grandfather training readings (split seed 71). For PCA, the pipeline drops absolute loudness axes, applies the training empirical rank transform, and removes log RMS as before. It then subtracts the linear effects of ten per-reading descriptors. The descriptor predictors are themselves adjusted for log RMS using the same training rows, so this step preserves the level adjustment. PCA then uses the same training-standardized SVD and keeps ten components. Measurements are adjusted in the original display units using the same descriptors and log RMS, with their training means preserved. The speech-level descriptor is excluded from the fit.

SNR uses the gap between active and quiet frames. It can correlate with voice quality, including harmonics-to-noise ratio, which can be lower for breathy voices. The modulation ratio is sensitive to speaking rhythm as well as room reverberation. Removing variation associated with these proxies can remove voice information. The variance tables quantify that trade-off but cannot identify the cause of the removed variation.

## Held-out recording-condition prediction

Five folds cover the 301 voices excluded from feature fitting, with one reading per voice (Grandfather first, Rainbow fallback). Probe penalties are selected per descriptor by three-fold CV on probe-training voices. R² pools squared errors and uses the training mean as baseline. The raw blocks use the benchmark's catalog-wide rank-normal scores. Full raw includes all Measurements axes, and the GP raw block excludes the benchmark's absolute-loudness axes. Speech level and log RMS are included as diagnostics.

| Descriptor | Original pc10 R² | Cleaned pc10 R² | Original raw R² | Cleaned raw R² | Original GP raw R² | Cleaned GP raw R² |
| --- | --- | --- | --- | --- | --- | --- |
| noise_floor_dbfs | 0.374 | 0.000 | 0.810 | 0.264 | 0.683 | 0.278 |
| snr_db | 0.388 | 0.000 | 0.807 | 0.244 | 0.674 | 0.255 |
| bandwidth_hz | 0.066 | 0.007 | 0.221 | 0.387 | 0.161 | 0.401 |
| noise_tilt_db_per_octave | 0.239 | -0.000 | 0.324 | 0.695 | 0.329 | 0.702 |
| clipping_fraction | 0.004 | -0.001 | 0.007 | 0.005 | 0.005 | 0.005 |
| dc_offset_fs | 0.009 | 0.072 | 0.004 | 0.110 | 0.010 | 0.114 |
| hum_50_db | 0.001 | 0.002 | 0.010 | 0.538 | 0.013 | 0.546 |
| hum_60_db | 0.077 | 0.032 | 0.069 | 0.583 | 0.069 | 0.584 |
| modulation_ratio_db | 0.310 | -0.003 | 0.519 | 0.782 | 0.505 | 0.786 |
| speech_level_dbfs | -0.011 | -0.002 | 0.865 | 0.570 | 0.769 | 0.553 |
| log2_original_rate_khz | 0.032 | -0.033 | 0.032 | 0.004 | 0.030 | 0.003 |
| log_rms | -0.011 | -0.007 | 0.872 | 0.568 | 0.783 | 0.552 |

Linear residualization removes fitted associations on the training readings before export. These probes measure what is recoverable on held-out voices after the benchmark's transformations, so the two results can differ.

## Changes in the acoustic space

Geometry uses the benchmark's Euclidean distances on the exported PC coordinates. The same-order Pearson correlations show movement in each axis. Absolute best-match correlations also allow axes to change order or sign. All PC correlations and passage agreement use speakers excluded from feature fitting.

| PC | Original variance % | Cleaned variance % | Same-order Pearson r | Best cleaned PC | Best match \|r\| | Original passage ρ | Cleaned passage ρ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PC1 | 23.450 | 22.810 | 0.892 | PC1 | 0.892 | 0.914 | 0.831 |
| PC2 | 10.980 | 11.330 | 0.926 | PC2 | 0.926 | 0.843 | 0.744 |
| PC3 | 7.474 | 7.715 | 0.956 | PC3 | 0.956 | 0.891 | 0.850 |
| PC4 | 6.560 | 5.811 | 0.698 | PC4 | 0.698 | 0.749 | 0.698 |
| PC5 | 5.222 | 5.272 | -0.728 | PC5 | 0.728 | 0.872 | 0.875 |
| PC6 | 4.699 | 4.818 | 0.692 | PC6 | 0.692 | 0.885 | 0.840 |
| PC7 | 4.409 | 4.329 | 0.424 | PC6 | 0.555 | 0.871 | 0.721 |
| PC8 | 3.918 | 3.741 | -0.403 | PC7 | 0.754 | 0.811 | 0.811 |
| PC9 | 2.849 | 2.596 | 0.750 | PC9 | 0.750 | 0.773 | 0.696 |
| PC10 | 2.178 | 2.278 | 0.958 | PC10 | 0.958 | 0.360 | 0.333 |

Held-out PC canonical correlations were 1.000, 0.997, 0.995, 0.982, 0.970, 0.963, 0.930, 0.823, 0.771, 0.662.

| Scope | PC kNN-10 overlap | Raw kNN-10 overlap |
| --- | --- | --- |
| Held-out voices | 0.464 | 0.470 |
| Full catalog | 0.383 | 0.410 |

## Measurements with the greatest variance loss

Loss is 100 × (1 − cleaned variance / original variance) on held-out voices. The prepared block compares against the existing rank- and level-adjusted PCA inputs. Raw compares against the unrounded measurements in display units.

| Block | Measurement | Variance lost % |
| --- | --- | --- |
| Prepared PCA inputs | Loudness peaks per second | 47.088 |
| Prepared PCA inputs | Slope 0–500 Hz, unvoiced, mean | 44.296 |
| Prepared PCA inputs | Slope 500–1500 Hz, unvoiced, mean | 42.790 |
| Prepared PCA inputs | Loudness, variation | 41.219 |
| Prepared PCA inputs | Unvoiced segment length, SD (s) | 39.735 |
| Prepared PCA inputs | Unvoiced segment length, mean (s) | 37.494 |
| Prepared PCA inputs | MFCC 1, variation | 23.252 |
| Prepared PCA inputs | Voiced segments per second | 23.087 |
| Prepared PCA inputs | Spectral flux, variation | 22.151 |
| Prepared PCA inputs | F2 level re F0, mean | 21.649 |
| Prepared PCA inputs | F3 level re F0, mean | 21.389 |
| Prepared PCA inputs | Slope 0–500 Hz, voiced, mean | 20.710 |
| Raw measurements | Equivalent sound level | 100.000 |
| Raw measurements | Spectral flux, mean | 71.561 |
| Raw measurements | Spectral flux, voiced, mean | 68.261 |
| Raw measurements | Loudness, 20th percentile | 63.316 |
| Raw measurements | Loudness, mean | 63.021 |
| Raw measurements | Loudness, 80th percentile | 59.599 |
| Raw measurements | Loudness, 20–80 range | 57.511 |
| Raw measurements | Loudness, median | 54.503 |
| Raw measurements | Loudness, rising slope | 50.806 |
| Raw measurements | Loudness, falling slope | 48.733 |
| Raw measurements | Loudness peaks per second | 48.343 |
| Raw measurements | Slope 500–1500 Hz, unvoiced, mean | 46.332 |

The joint contribution of SNR and modulation is the additional variance removed when both predictors are included, with all other descriptors held fixed. The table includes the largest changes and the harmonics-to-noise measurements.

| Prepared PCA input | Total variance lost % | Additional loss with SNR and modulation (pp) |
| --- | --- | --- |
| Loudness peaks per second | 47.088 | 36.385 |
| Unvoiced segment length, mean (s) | 37.494 | 21.152 |
| Unvoiced segment length, SD (s) | 39.735 | 16.181 |
| Voiced segments per second | 23.087 | 14.306 |
| Spectral flux, unvoiced, mean | 19.780 | 14.124 |
| F3 level re F0, mean | 21.389 | 12.376 |
| F2 level re F0, mean | 21.649 | 12.290 |
| F2 level re F0, variation | 18.392 | 10.633 |
| H1–A3, variation | -2.802 | -10.341 |
| F1 level re F0, mean | 17.833 | 10.091 |
| Harmonics-to-noise, mean | -7.872 | -9.422 |
| Harmonics-to-noise, variation | -2.383 | -9.655 |

## Paired simulated searches

The page rule was `mix-bald50-modes50-w40+ep-rawmix-lag18`, with a budget of 200 comparisons.
Each of the four model/taste combinations used all 10 standard families, choice SNR 0.5 and
1.4, and fresh tune reps 200–202. That is 60 sessions per combination and 240 total. The
sweep finished in about seven minutes on one Colab worker.

Within each taste catalog, the two models faced the same utility, nuisance settings and random
answer stream. The taste generator received only the specified acoustic catalog. The cleaned
catalog still carries detectable recording signal in its raw block, so cleaned-feature tastes
are only a proxy for tastes independent of recording conditions.

The tables use the 200-comparison checkpoint and average eligible families equally. Accuracy
divides each Spearman score by the larger of that listener's two cross-validated PC ceilings,
giving both models a common denominator. Worst family is the lowest family mean accuracy
for each model. Liked-area coverage is the fraction of true areas present in the shortlist,
measured for listeners with more than one area. Regret is lower when the shortlist contains a
voice closer to the listener's favorite. Null overconfidence is mean `|p − 0.5|` when there is no
preference. Differences are cleaned model minus original model, with 95% bootstrap intervals
from resampling paired listeners within families.

| Taste features | Metric | Original model | Cleaned model | Paired change [95% interval] | Pairs |
| --- | --- | --- | --- | --- | --- |
| Cleaned | Spearman | 0.547 | 0.607 | +0.060 [+0.035, +0.082] | 54 |
| Cleaned | Accuracy / shared ceiling | 0.792 | 0.883 | +0.091 [+0.055, +0.123] | 54 |
| Cleaned | kNN-20 liked areas found | 0.361 | 0.583 | +0.222 [+0.042, +0.403] | 10 |
| Cleaned | kNN-20 shortlist regret | 0.119 | 0.128 | +0.009 [-0.035, +0.052] | 54 |
| Cleaned | Plain top-10 liked areas found | 0.431 | 0.472 | +0.042 [-0.069, +0.153] | 10 |
| Cleaned | Plain top-10 shortlist regret | 0.109 | 0.115 | +0.006 [-0.033, +0.044] | 54 |
| Cleaned | Null overconfidence | 0.070 | 0.049 | -0.021 [-0.037, -0.008] | 6 |
| Cleaned | Worst family accuracy | 0.644 (multi) | 0.722 (peak) | +0.078 [-0.100, +0.223] | 54 |
| Original | Spearman | 0.600 | 0.531 | -0.069 [-0.090, -0.046] | 54 |
| Original | Accuracy / shared ceiling | 0.874 | 0.772 | -0.102 [-0.143, -0.060] | 54 |
| Original | kNN-20 liked areas found | 0.528 | 0.542 | +0.014 [-0.056, +0.083] | 10 |
| Original | kNN-20 shortlist regret | 0.151 | 0.162 | +0.011 [-0.032, +0.055] | 54 |
| Original | Plain top-10 liked areas found | 0.583 | 0.542 | -0.042 [-0.181, +0.097] | 10 |
| Original | Plain top-10 shortlist regret | 0.145 | 0.151 | +0.006 [-0.031, +0.043] | 54 |
| Original | Null overconfidence | 0.064 | 0.048 | -0.017 [-0.026, -0.007] | 6 |
| Original | Worst family accuracy | 0.567 (multi) | 0.531 (interaction) | -0.036 [-0.317, +0.161] | 54 |

| Taste features | Choice SNR | Spearman change [95% interval] | kNN-20 liked areas change [95% interval] |
| --- | --- | --- | --- |
| Cleaned | 0.5 | +0.056 [+0.022, +0.088] | +0.236 [+0.056, +0.417] |
| Cleaned | 1.4 | +0.064 [+0.044, +0.088] | -0.167 [-0.250, +0.000] |
| Original | 0.5 | -0.068 [-0.105, -0.035] | +0.042 [-0.056, +0.139] |
| Original | 1.4 | -0.069 [-0.090, -0.049] | -0.167 [-0.250, +0.000] |

## Recommendation

Keep the original features in the live model. The cleaned model improved rank correlation for
cleaned-feature tastes at both SNRs and improved kNN-20 coverage by 0.222 overall. That coverage
gain came from the idiosyncratic and shared families. In the dedicated multi-area family,
coverage fell from 0.667 to 0.542 across six paired listeners, a change of −0.125 [−0.208, −0.042].
The worst-family accuracy change was uncertain, and neither shortlist showed a clear change in regret. With
original-feature tastes the cleaned model lost 0.069 Spearman overall and had lower worst-family
accuracy, with the largest family losses on interaction and idiosyncratic tastes.

The cleaned PCs are a promising result on their own. Noise floor and SNR R² both fell from about
0.38 to zero, and the first three PCs retained correlations of 0.89–0.96 with the original axes.
The raw block the live GP would use still predicts noise floor and SNR with R² of 0.28 and 0.26,
and predicts hum and modulation much better than the original block. The cleaning also shifts
neighborhoods and removes substantial variation in timing measurements. The evidence supports
retaining the original combined inputs while evaluating the cleaned PCs independently of these
raw residuals.

The diagnostic catalog and tables can be rebuilt with `OPENBLAS_NUM_THREADS=1 python -m scripts.clean_recordings`.
Use `--input`, `--quality` and `--voices` when the source data live in a separate checkout.
The paired sweep is specified in [recording-cleaning.toml](../../bench/configs/recording-cleaning.toml).
