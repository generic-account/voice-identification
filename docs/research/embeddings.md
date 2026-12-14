# Speaker embeddings · offline analysis

857 catalog voices, 1714 readings, 857 paired voices. Readings per passage were grandfather 857, rainbow 857.

Source audio is CLAC (Haulcy & Glass, 2021), licensed CC BY-SA 4.0.

Recording descriptors are acoustic proxies. Speech dynamics can affect SNR, bandwidth, tilt and the reverberation proxy. Linear R² measures the signal recovered by these ridge probes. Negative R² indicates higher prediction error than the training-mean baseline.

The pooled analysis averages the available passages equally for each voice. The acoustic reference uses the benchmark’s Grandfather-first, Rainbow-fallback measurements. The raw leakage baseline includes all raw axes. The filtered raw block in pc10+raw excludes the benchmark’s absolute-loudness axes (†).

Each outer fold holds out voices for evaluation, with disjoint groups of remaining voices for fitting the cleaner and training ridge probes. Both passages of a speaker stay in the same group. R² sums squared errors and training-mean baseline errors across folds. Embedding PC targets are fitted inside the probe-training split and ordered by explained variance. Ridge uses column-scaled predictors and a penalty of 0.02 per training row. NAP rank is tuned by an inner three-way CV on the cleaner-training voices, minimizing mean positive quality-prediction R² with a 0.005 tolerance for smaller ranks.

CCA and neighbour overlap use the full-data representations. Neighbours use Euclidean distance on standardized embedding PCs and the existing PC coordinates. The combined acoustic space sums squared distances after median-distance scaling of each block.

## Recording conditions in the acoustic reference

| Descriptor | pc10 R² | Raw R² | Raw without absolute loudness R² |
| --- | --- | --- | --- |
| noise_floor_dbfs | 0.367 | 0.758 | 0.664 |
| snr_db | 0.373 | 0.763 | 0.680 |
| bandwidth_hz | 0.112 | 0.230 | 0.205 |
| noise_tilt_db_per_octave | 0.221 | 0.355 | 0.321 |
| clipping_fraction | -0.008 | -0.162 | -0.154 |
| dc_offset_fs | -0.018 | -0.286 | -0.264 |
| hum_50_db | -0.030 | -0.180 | -0.153 |
| hum_60_db | 0.022 | 0.191 | 0.201 |
| modulation_ratio_db | 0.280 | 0.423 | 0.411 |
| speech_level_dbfs | -0.033 | 0.858 | 0.773 |
| log2_original_rate_khz | -0.016 | -0.167 | -0.137 |

## ecapa

Speaker embedding head.

NAP removed 0 directions in the full-data fit. The five outer folds used 0, 0, 0, 0, 0 directions.

Speaker identification uses cosine and averages both directions. Held-out galleries contained 171–172 paired speakers. The full gallery is descriptive. Microphone and room may be shared across a speaker’s readings.


| Method | Held-out rank-1 | Held-out MRR | Full-gallery rank-1 | Full-gallery MRR |
| --- | --- | --- | --- | --- |
| original | 1.000 | 1.000 | 0.997 | 0.998 |
| residual | 0.999 | 1.000 | 0.996 | 0.997 |
| nap | 1.000 | 1.000 | 0.997 | 0.998 |

#### Channel leakage · pooled

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | -0.032 | -0.128 | -0.032 |
| Quality from embedding · snr_db | 0.053 | -0.154 | 0.053 |
| Quality from embedding · bandwidth_hz | -0.061 | -0.201 | -0.061 |
| Quality from embedding · noise_tilt_db_per_octave | -0.497 | -0.198 | -0.497 |
| Quality from embedding · clipping_fraction | -0.609 | -0.260 | -0.609 |
| Quality from embedding · dc_offset_fs | -0.646 | -0.221 | -0.646 |
| Quality from embedding · hum_50_db | -0.721 | -0.137 | -0.721 |
| Quality from embedding · hum_60_db | -0.714 | 0.055 | -0.714 |
| Quality from embedding · modulation_ratio_db | 0.064 | -0.151 | 0.064 |
| Quality from embedding · speech_level_dbfs | -0.419 | -0.151 | -0.419 |
| Quality from embedding · log2_original_rate_khz | -0.698 | 0.153 | -0.698 |
| Embedding PC1 from quality | 0.042 | 0.299 | 0.042 |
| Embedding PC2 from quality | -0.028 | -0.005 | -0.028 |
| Embedding PC3 from quality | -0.040 | -0.005 | -0.040 |
| Embedding PC4 from quality | -0.154 | -0.068 | -0.154 |
| Embedding PC5 from quality | -0.037 | 0.020 | -0.037 |
| Embedding PC6 from quality | -0.074 | 0.021 | -0.074 |
| Embedding PC7 from quality | -0.011 | 0.050 | -0.011 |
| Embedding PC8 from quality | -0.065 | 0.011 | -0.065 |
| Embedding PC9 from quality | -0.031 | -0.001 | -0.031 |
| Embedding PC10 from quality | -0.038 | 0.013 | -0.038 |
| Embedding PC11 from quality | -0.006 | -0.011 | -0.006 |
| Embedding PC12 from quality | -0.031 | 0.005 | -0.031 |
| Embedding PC13 from quality | -0.020 | -0.018 | -0.020 |
| Embedding PC14 from quality | -0.050 | 0.006 | -0.050 |
| Embedding PC15 from quality | -0.085 | -0.081 | -0.085 |
| Embedding PC16 from quality | -0.026 | -0.016 | -0.026 |
| Embedding PC17 from quality | -0.050 | -0.003 | -0.050 |
| Embedding PC18 from quality | -0.035 | -0.006 | -0.035 |
| Embedding PC19 from quality | -0.073 | -0.002 | -0.073 |
| Embedding PC20 from quality | -0.023 | 0.044 | -0.023 |

#### Channel leakage · grandfather

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | -0.054 | -0.129 | -0.054 |
| Quality from embedding · snr_db | 0.033 | -0.170 | 0.033 |
| Quality from embedding · bandwidth_hz | -0.017 | -0.175 | -0.017 |
| Quality from embedding · noise_tilt_db_per_octave | -0.525 | -0.250 | -0.525 |
| Quality from embedding · clipping_fraction | -0.658 | 0.100 | -0.658 |
| Quality from embedding · dc_offset_fs | -0.657 | -0.146 | -0.657 |
| Quality from embedding · hum_50_db | -0.855 | -0.052 | -0.855 |
| Quality from embedding · hum_60_db | -0.595 | 0.051 | -0.595 |
| Quality from embedding · modulation_ratio_db | 0.165 | -0.118 | 0.165 |
| Quality from embedding · speech_level_dbfs | -0.419 | -0.235 | -0.419 |
| Quality from embedding · log2_original_rate_khz | -0.678 | 0.167 | -0.678 |
| Embedding PC1 from quality | 0.007 | 0.345 | 0.007 |
| Embedding PC2 from quality | -0.041 | -0.002 | -0.041 |
| Embedding PC3 from quality | -0.059 | 0.029 | -0.059 |
| Embedding PC4 from quality | -0.063 | 0.058 | -0.063 |
| Embedding PC5 from quality | -0.022 | 0.018 | -0.022 |
| Embedding PC6 from quality | -0.032 | 0.058 | -0.032 |
| Embedding PC7 from quality | -0.007 | 0.066 | -0.007 |
| Embedding PC8 from quality | -0.074 | 0.032 | -0.074 |
| Embedding PC9 from quality | -0.011 | 0.018 | -0.011 |
| Embedding PC10 from quality | -0.009 | 0.052 | -0.009 |
| Embedding PC11 from quality | 0.001 | 0.044 | 0.001 |
| Embedding PC12 from quality | -0.013 | 0.022 | -0.013 |
| Embedding PC13 from quality | -0.015 | 0.080 | -0.015 |
| Embedding PC14 from quality | -0.016 | -0.003 | -0.016 |
| Embedding PC15 from quality | -0.042 | -0.001 | -0.042 |
| Embedding PC16 from quality | -0.045 | -0.012 | -0.045 |
| Embedding PC17 from quality | -0.037 | -0.035 | -0.037 |
| Embedding PC18 from quality | -0.028 | 0.001 | -0.028 |
| Embedding PC19 from quality | -0.051 | 0.027 | -0.051 |
| Embedding PC20 from quality | -0.056 | 0.010 | -0.056 |

#### Channel leakage · rainbow

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | -0.142 | -0.067 | -0.142 |
| Quality from embedding · snr_db | -0.094 | -0.080 | -0.094 |
| Quality from embedding · bandwidth_hz | -0.121 | -0.219 | -0.121 |
| Quality from embedding · noise_tilt_db_per_octave | -0.539 | -0.042 | -0.539 |
| Quality from embedding · clipping_fraction | -0.758 | -0.582 | -0.758 |
| Quality from embedding · dc_offset_fs | -0.698 | -0.277 | -0.698 |
| Quality from embedding · hum_50_db | -0.595 | 0.118 | -0.595 |
| Quality from embedding · hum_60_db | -0.886 | 0.079 | -0.886 |
| Quality from embedding · modulation_ratio_db | -0.277 | 0.057 | -0.277 |
| Quality from embedding · speech_level_dbfs | -0.454 | -0.114 | -0.454 |
| Quality from embedding · log2_original_rate_khz | -0.698 | 0.080 | -0.698 |
| Embedding PC1 from quality | 0.028 | 0.241 | 0.028 |
| Embedding PC2 from quality | -0.069 | 0.010 | -0.069 |
| Embedding PC3 from quality | -0.065 | -0.038 | -0.065 |
| Embedding PC4 from quality | -0.152 | 0.004 | -0.152 |
| Embedding PC5 from quality | -0.101 | -0.065 | -0.101 |
| Embedding PC6 from quality | -0.050 | -0.020 | -0.050 |
| Embedding PC7 from quality | -0.033 | 0.008 | -0.033 |
| Embedding PC8 from quality | -0.085 | 0.033 | -0.085 |
| Embedding PC9 from quality | -0.080 | 0.012 | -0.080 |
| Embedding PC10 from quality | -0.048 | -0.021 | -0.048 |
| Embedding PC11 from quality | -0.048 | -0.044 | -0.048 |
| Embedding PC12 from quality | -0.075 | -0.011 | -0.075 |
| Embedding PC13 from quality | -0.066 | -0.009 | -0.066 |
| Embedding PC14 from quality | -0.151 | -0.244 | -0.151 |
| Embedding PC15 from quality | -0.085 | 0.010 | -0.085 |
| Embedding PC16 from quality | 0.002 | 0.025 | 0.002 |
| Embedding PC17 from quality | -0.044 | -0.010 | -0.044 |
| Embedding PC18 from quality | -0.016 | 0.006 | -0.016 |
| Embedding PC19 from quality | -0.138 | -0.002 | -0.138 |
| Embedding PC20 from quality | -0.040 | -0.104 | -0.040 |


| Method | kNN-10 overlap with pc10 | kNN-10 overlap with pc10+raw | CCA canonical correlations with pc10 |
| --- | --- | --- | --- |
| original | 0.031 | 0.031 | 0.788, 0.633, 0.547, 0.459, 0.438, 0.352, 0.322, 0.272, 0.241, 0.147 |
| residual | 0.025 | 0.028 | 0.763, 0.638, 0.472, 0.400, 0.368, 0.340, 0.325, 0.218, 0.177, 0.125 |
| nap | 0.031 | 0.031 | 0.788, 0.633, 0.547, 0.459, 0.438, 0.352, 0.322, 0.272, 0.241, 0.147 |


| Acoustic comparison · held-out R² | original | residual | nap |
| --- | --- | --- | --- |
| Explorer PC1 from embedding | 0.374 | 0.259 | 0.374 |
| Explorer PC2 from embedding | 0.368 | 0.398 | 0.368 |
| Explorer PC3 from embedding | 0.104 | 0.115 | 0.104 |
| Explorer PC4 from embedding | 0.138 | -0.137 | 0.138 |
| Explorer PC5 from embedding | 0.143 | 0.010 | 0.143 |
| Explorer PC6 from embedding | 0.119 | 0.078 | 0.119 |
| Explorer PC7 from embedding | 0.221 | 0.127 | 0.221 |
| Explorer PC8 from embedding | 0.055 | -0.063 | 0.055 |
| Explorer PC9 from embedding | 0.029 | -0.159 | 0.029 |
| Explorer PC10 from embedding | -0.617 | -0.565 | -0.617 |
| Pitch, mean (Hz) from embedding | 0.461 | 0.376 | 0.461 |
| Pitch, variation from embedding | 0.269 | 0.207 | 0.269 |
| Pitch, 20th percentile (Hz) from embedding | 0.553 | 0.484 | 0.553 |
| Pitch, median (Hz) from embedding | 0.608 | 0.552 | 0.608 |
| Pitch, 80th percentile (Hz) from embedding | 0.332 | 0.301 | 0.332 |
| Pitch, 20–80 range (st) from embedding | 0.153 | 0.129 | 0.153 |
| Pitch, rising slope (st) from embedding | -0.265 | -0.253 | -0.265 |
| Pitch, rising slope variation (st) from embedding | -0.419 | -0.379 | -0.419 |
| Pitch, falling slope (st) from embedding | -0.399 | -0.445 | -0.399 |
| Pitch, falling slope variation (st) from embedding | -0.580 | -0.589 | -0.580 |
| Loudness, mean † from embedding | 0.164 | 0.098 | 0.164 |
| Loudness, variation from embedding | 0.138 | -0.136 | 0.138 |
| Loudness, 20th percentile † from embedding | -0.022 | -0.154 | -0.022 |
| Loudness, median † from embedding | 0.112 | 0.046 | 0.112 |
| Loudness, 80th percentile † from embedding | 0.218 | 0.126 | 0.218 |
| Loudness, 20–80 range † from embedding | 0.245 | 0.100 | 0.245 |
| Loudness, rising slope † from embedding | 0.109 | 0.115 | 0.109 |
| Loudness, rising slope variation † from embedding | -0.047 | 0.046 | -0.047 |
| Loudness, falling slope † from embedding | 0.077 | 0.063 | 0.077 |
| Loudness, falling slope variation † from embedding | -0.098 | -0.013 | -0.098 |
| Spectral flux, mean from embedding | -0.001 | -0.053 | -0.001 |
| Spectral flux, variation from embedding | 0.035 | -0.074 | 0.035 |
| MFCC 1, mean from embedding | 0.348 | 0.207 | 0.348 |
| MFCC 1, variation from embedding | 0.036 | -0.142 | 0.036 |
| MFCC 2, mean from embedding | 0.238 | 0.150 | 0.238 |
| MFCC 2, variation from embedding | -0.558 | -0.559 | -0.558 |
| MFCC 3, mean from embedding | 0.073 | 0.036 | 0.073 |
| MFCC 3, variation from embedding | -0.724 | -0.679 | -0.724 |
| MFCC 4, mean from embedding | 0.163 | 0.153 | 0.163 |
| MFCC 4, variation from embedding | -0.817 | -0.834 | -0.817 |
| Jitter, mean from embedding | -0.080 | -0.149 | -0.080 |
| Jitter, variation from embedding | -0.354 | -0.387 | -0.354 |
| Shimmer, mean (dB) from embedding | 0.246 | 0.130 | 0.246 |
| Shimmer, variation from embedding | 0.237 | 0.159 | 0.237 |
| Harmonics-to-noise, mean (dB) from embedding | 0.530 | 0.462 | 0.530 |
| Harmonics-to-noise, variation from embedding | 0.217 | 0.100 | 0.217 |
| H1–H2, mean (dB) from embedding | 0.273 | 0.205 | 0.273 |
| H1–H2, variation from embedding | -0.681 | -0.690 | -0.681 |
| H1–A3, mean (dB) from embedding | 0.528 | 0.424 | 0.528 |
| H1–A3, variation from embedding | 0.227 | 0.076 | 0.227 |
| F1, mean (Hz) from embedding | -0.130 | -0.120 | -0.130 |
| F1, variation from embedding | 0.090 | -0.021 | 0.090 |
| F1 bandwidth, mean (Hz) from embedding | 0.103 | 0.055 | 0.103 |
| F1 bandwidth, variation from embedding | 0.152 | 0.064 | 0.152 |
| F1 level re F0, mean (dB) from embedding | 0.237 | 0.079 | 0.237 |
| F1 level re F0, variation from embedding | 0.266 | 0.119 | 0.266 |
| F2, mean (Hz) from embedding | -0.157 | -0.163 | -0.157 |
| F2, variation from embedding | -0.002 | -0.086 | -0.002 |
| F2 bandwidth, mean (Hz) from embedding | 0.056 | 0.021 | 0.056 |
| F2 bandwidth, variation from embedding | 0.050 | 0.033 | 0.050 |
| F2 level re F0, mean (dB) from embedding | 0.300 | 0.135 | 0.300 |
| F2 level re F0, variation from embedding | 0.372 | 0.213 | 0.372 |
| F3, mean (Hz) from embedding | 0.070 | 0.052 | 0.070 |
| F3, variation from embedding | 0.092 | -0.046 | 0.092 |
| F3 bandwidth, mean (Hz) from embedding | -0.145 | -0.258 | -0.145 |
| F3 bandwidth, variation from embedding | 0.141 | 0.040 | 0.141 |
| F3 level re F0, mean (dB) from embedding | 0.306 | 0.143 | 0.306 |
| F3 level re F0, variation from embedding | 0.404 | 0.259 | 0.404 |
| Alpha ratio, voiced, mean (dB) from embedding | 0.467 | 0.341 | 0.467 |
| Alpha ratio, voiced, variation from embedding | 0.028 | -0.123 | 0.028 |
| Hammarberg index, voiced, mean from embedding | 0.504 | 0.417 | 0.504 |
| Hammarberg index, voiced, variation from embedding | 0.218 | 0.096 | 0.218 |
| Slope 0–500 Hz, voiced, mean from embedding | -0.025 | -0.013 | -0.025 |
| Slope 0–500 Hz, voiced, variation from embedding | -0.163 | -0.152 | -0.163 |
| Slope 500–1500 Hz, voiced, mean from embedding | 0.075 | 0.031 | 0.075 |
| Slope 500–1500 Hz, voiced, variation from embedding | -0.062 | -0.164 | -0.062 |
| Spectral flux, voiced, mean from embedding | -0.045 | -0.041 | -0.045 |
| Spectral flux, voiced, variation from embedding | -0.145 | -0.180 | -0.145 |
| MFCC 1, voiced, mean from embedding | 0.509 | 0.347 | 0.509 |
| MFCC 1, voiced, variation from embedding | 0.236 | 0.089 | 0.236 |
| MFCC 2, voiced, mean from embedding | 0.465 | 0.366 | 0.465 |
| MFCC 2, voiced, variation from embedding | -0.639 | -0.664 | -0.639 |
| MFCC 3, voiced, mean from embedding | 0.254 | 0.185 | 0.254 |
| MFCC 3, voiced, variation from embedding | -0.824 | -0.831 | -0.824 |
| MFCC 4, voiced, mean from embedding | 0.305 | 0.308 | 0.305 |
| MFCC 4, voiced, variation from embedding | -0.563 | -0.566 | -0.563 |
| Alpha ratio, unvoiced, mean (dB) from embedding | -0.030 | -0.091 | -0.030 |
| Hammarberg index, unvoiced, mean from embedding | -0.061 | -0.116 | -0.061 |
| Slope 0–500 Hz, unvoiced, mean from embedding | -0.144 | -0.228 | -0.144 |
| Slope 500–1500 Hz, unvoiced, mean from embedding | -0.142 | -0.227 | -0.142 |
| Spectral flux, unvoiced, mean from embedding | -0.116 | -0.046 | -0.116 |
| Loudness peaks per second from embedding | 0.186 | -0.157 | 0.186 |
| Voiced segments per second from embedding | 0.138 | -0.170 | 0.138 |
| Voiced segment length, mean (s) from embedding | 0.370 | 0.112 | 0.370 |
| Voiced segment length, SD (s) from embedding | 0.136 | -0.105 | 0.136 |
| Unvoiced segment length, mean (s) from embedding | 0.092 | -0.119 | 0.092 |
| Unvoiced segment length, SD (s) from embedding | -0.083 | -0.215 | -0.083 |
| Equivalent sound level (dB) † from embedding | -0.132 | -0.133 | -0.132 |
| Embedding PC1 from pc10+raw | 0.575 | 0.225 | 0.575 |
| Embedding PC2 from pc10+raw | 0.077 | 0.125 | 0.077 |
| Embedding PC3 from pc10+raw | 0.131 | 0.167 | 0.131 |
| Embedding PC4 from pc10+raw | 0.182 | 0.120 | 0.182 |
| Embedding PC5 from pc10+raw | 0.210 | 0.181 | 0.210 |
| Embedding PC6 from pc10+raw | 0.155 | 0.060 | 0.155 |
| Embedding PC7 from pc10+raw | 0.076 | 0.123 | 0.076 |
| Embedding PC8 from pc10+raw | 0.018 | 0.135 | 0.018 |
| Embedding PC9 from pc10+raw | 0.084 | 0.072 | 0.084 |
| Embedding PC10 from pc10+raw | 0.084 | 0.038 | 0.084 |
| Embedding PC11 from pc10+raw | 0.057 | 0.054 | 0.057 |
| Embedding PC12 from pc10+raw | -0.010 | 0.087 | -0.010 |
| Embedding PC13 from pc10+raw | -0.017 | -0.001 | -0.017 |
| Embedding PC14 from pc10+raw | -0.152 | -0.147 | -0.152 |
| Embedding PC15 from pc10+raw | -0.035 | -0.106 | -0.035 |
| Embedding PC16 from pc10+raw | -0.018 | -0.161 | -0.018 |
| Embedding PC17 from pc10+raw | -0.058 | -0.051 | -0.058 |
| Embedding PC18 from pc10+raw | 0.016 | -0.043 | 0.016 |
| Embedding PC19 from pc10+raw | -0.060 | 0.032 | -0.060 |
| Embedding PC20 from pc10+raw | -0.018 | -0.018 | -0.018 |

## wavlm-base-plus-early

Mean of mean/std-pooled hidden layers 0–4.

NAP removed 8 directions in the full-data fit. The five outer folds used 11, 8, 6, 8, 8 directions.

Speaker identification uses cosine and averages both directions. Held-out galleries contained 171–172 paired speakers. The full gallery is descriptive. Microphone and room may be shared across a speaker’s readings.


| Method | Held-out rank-1 | Held-out MRR | Full-gallery rank-1 | Full-gallery MRR |
| --- | --- | --- | --- | --- |
| original | 0.988 | 0.991 | 0.980 | 0.985 |
| residual | 0.986 | 0.991 | 0.974 | 0.981 |
| nap | 0.997 | 0.998 | 0.993 | 0.995 |

#### Channel leakage · pooled

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.858 | 0.307 | 0.280 |
| Quality from embedding · snr_db | 0.877 | 0.286 | 0.279 |
| Quality from embedding · bandwidth_hz | 0.469 | 0.362 | 0.144 |
| Quality from embedding · noise_tilt_db_per_octave | 0.405 | 0.275 | 0.021 |
| Quality from embedding · clipping_fraction | -0.708 | 0.148 | -0.659 |
| Quality from embedding · dc_offset_fs | -0.732 | 0.307 | -0.656 |
| Quality from embedding · hum_50_db | -0.817 | 0.302 | -0.825 |
| Quality from embedding · hum_60_db | 0.001 | 0.431 | -0.135 |
| Quality from embedding · modulation_ratio_db | 0.480 | 0.285 | 0.061 |
| Quality from embedding · speech_level_dbfs | 0.534 | 0.389 | 0.155 |
| Quality from embedding · log2_original_rate_khz | -0.492 | 0.595 | -0.520 |
| Embedding PC1 from quality | 0.671 | 0.115 | -0.009 |
| Embedding PC2 from quality | 0.373 | 0.173 | -0.043 |
| Embedding PC3 from quality | 0.084 | -0.006 | -0.025 |
| Embedding PC4 from quality | 0.029 | 0.134 | -0.001 |
| Embedding PC5 from quality | -0.009 | 0.009 | -0.040 |
| Embedding PC6 from quality | 0.074 | 0.013 | -0.024 |
| Embedding PC7 from quality | 0.055 | -0.012 | -0.054 |
| Embedding PC8 from quality | 0.019 | -0.017 | 0.008 |
| Embedding PC9 from quality | -0.009 | 0.020 | -0.037 |
| Embedding PC10 from quality | 0.016 | -0.005 | -0.065 |
| Embedding PC11 from quality | 0.055 | 0.002 | -0.102 |
| Embedding PC12 from quality | 0.030 | -0.031 | -0.066 |
| Embedding PC13 from quality | 0.035 | 0.076 | -0.016 |
| Embedding PC14 from quality | 0.018 | 0.024 | 0.010 |
| Embedding PC15 from quality | 0.037 | 0.010 | -0.017 |
| Embedding PC16 from quality | 0.026 | -0.026 | 0.002 |
| Embedding PC17 from quality | -0.101 | 0.038 | -0.007 |
| Embedding PC18 from quality | -0.046 | -0.060 | -0.012 |
| Embedding PC19 from quality | 0.094 | -0.020 | -0.051 |
| Embedding PC20 from quality | 0.049 | 0.000 | -0.038 |

#### Channel leakage · grandfather

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.828 | 0.497 | 0.389 |
| Quality from embedding · snr_db | 0.837 | 0.483 | 0.379 |
| Quality from embedding · bandwidth_hz | 0.439 | 0.429 | 0.172 |
| Quality from embedding · noise_tilt_db_per_octave | 0.311 | 0.346 | 0.022 |
| Quality from embedding · clipping_fraction | -0.603 | 0.535 | -0.564 |
| Quality from embedding · dc_offset_fs | -0.555 | 0.309 | -0.536 |
| Quality from embedding · hum_50_db | -0.820 | 0.403 | -0.826 |
| Quality from embedding · hum_60_db | 0.036 | 0.543 | -0.046 |
| Quality from embedding · modulation_ratio_db | 0.506 | 0.489 | 0.228 |
| Quality from embedding · speech_level_dbfs | 0.470 | 0.409 | 0.126 |
| Quality from embedding · log2_original_rate_khz | -0.473 | 0.614 | -0.505 |
| Embedding PC1 from quality | 0.616 | 0.147 | -0.008 |
| Embedding PC2 from quality | 0.422 | 0.209 | -0.034 |
| Embedding PC3 from quality | 0.127 | -0.009 | -0.028 |
| Embedding PC4 from quality | 0.025 | 0.142 | -0.007 |
| Embedding PC5 from quality | 0.030 | 0.019 | -0.016 |
| Embedding PC6 from quality | 0.020 | 0.030 | -0.017 |
| Embedding PC7 from quality | 0.063 | 0.062 | -0.016 |
| Embedding PC8 from quality | 0.063 | 0.020 | 0.013 |
| Embedding PC9 from quality | -0.049 | 0.048 | -0.028 |
| Embedding PC10 from quality | 0.032 | -0.009 | -0.035 |
| Embedding PC11 from quality | 0.043 | 0.014 | -0.017 |
| Embedding PC12 from quality | 0.060 | 0.030 | -0.077 |
| Embedding PC13 from quality | 0.014 | 0.106 | 0.018 |
| Embedding PC14 from quality | 0.056 | 0.012 | 0.000 |
| Embedding PC15 from quality | 0.005 | 0.027 | 0.008 |
| Embedding PC16 from quality | 0.032 | 0.035 | -0.004 |
| Embedding PC17 from quality | 0.011 | 0.034 | -0.039 |
| Embedding PC18 from quality | 0.044 | 0.001 | 0.013 |
| Embedding PC19 from quality | 0.034 | 0.012 | -0.025 |
| Embedding PC20 from quality | 0.032 | 0.032 | 0.032 |

#### Channel leakage · rainbow

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.791 | 0.258 | 0.204 |
| Quality from embedding · snr_db | 0.815 | 0.264 | 0.207 |
| Quality from embedding · bandwidth_hz | 0.388 | 0.303 | 0.098 |
| Quality from embedding · noise_tilt_db_per_octave | 0.284 | 0.360 | -0.070 |
| Quality from embedding · clipping_fraction | -0.746 | -0.143 | -0.753 |
| Quality from embedding · dc_offset_fs | -0.789 | 0.195 | -0.695 |
| Quality from embedding · hum_50_db | -0.751 | 0.470 | -0.763 |
| Quality from embedding · hum_60_db | -0.191 | 0.386 | -0.360 |
| Quality from embedding · modulation_ratio_db | 0.330 | 0.498 | 0.059 |
| Quality from embedding · speech_level_dbfs | 0.484 | 0.281 | 0.096 |
| Quality from embedding · log2_original_rate_khz | -0.487 | 0.507 | -0.469 |
| Embedding PC1 from quality | 0.569 | 0.049 | -0.031 |
| Embedding PC2 from quality | 0.321 | 0.174 | -0.087 |
| Embedding PC3 from quality | 0.012 | -0.011 | -0.036 |
| Embedding PC4 from quality | 0.032 | 0.135 | 0.005 |
| Embedding PC5 from quality | 0.010 | -0.005 | -0.033 |
| Embedding PC6 from quality | 0.048 | -0.017 | -0.011 |
| Embedding PC7 from quality | 0.040 | 0.002 | -0.033 |
| Embedding PC8 from quality | -0.048 | 0.010 | -0.033 |
| Embedding PC9 from quality | 0.019 | 0.030 | -0.037 |
| Embedding PC10 from quality | -0.013 | -0.012 | -0.186 |
| Embedding PC11 from quality | 0.032 | 0.001 | -0.111 |
| Embedding PC12 from quality | -0.039 | -0.011 | -0.034 |
| Embedding PC13 from quality | 0.045 | 0.055 | -0.114 |
| Embedding PC14 from quality | 0.004 | 0.009 | -0.022 |
| Embedding PC15 from quality | 0.013 | 0.015 | -0.045 |
| Embedding PC16 from quality | 0.029 | -0.031 | -0.035 |
| Embedding PC17 from quality | -0.361 | -0.087 | -0.052 |
| Embedding PC18 from quality | 0.019 | -0.022 | -0.046 |
| Embedding PC19 from quality | 0.027 | -0.051 | -0.151 |
| Embedding PC20 from quality | 0.018 | -0.026 | -0.217 |


| Method | kNN-10 overlap with pc10 | kNN-10 overlap with pc10+raw | CCA canonical correlations with pc10 |
| --- | --- | --- | --- |
| original | 0.092 | 0.114 | 0.924, 0.903, 0.869, 0.838, 0.814, 0.789, 0.724, 0.664, 0.633, 0.246 |
| residual | 0.076 | 0.091 | 0.906, 0.883, 0.824, 0.784, 0.745, 0.653, 0.604, 0.595, 0.495, 0.231 |
| nap | 0.060 | 0.079 | 0.895, 0.878, 0.807, 0.744, 0.676, 0.565, 0.544, 0.439, 0.344, 0.214 |


| Acoustic comparison · held-out R² | original | residual | nap |
| --- | --- | --- | --- |
| Explorer PC1 from embedding | 0.736 | 0.644 | 0.673 |
| Explorer PC2 from embedding | 0.769 | 0.734 | 0.724 |
| Explorer PC3 from embedding | 0.705 | 0.656 | 0.668 |
| Explorer PC4 from embedding | 0.664 | 0.457 | 0.479 |
| Explorer PC5 from embedding | 0.615 | 0.495 | 0.538 |
| Explorer PC6 from embedding | 0.795 | 0.715 | 0.718 |
| Explorer PC7 from embedding | 0.671 | 0.538 | 0.545 |
| Explorer PC8 from embedding | 0.561 | 0.491 | 0.495 |
| Explorer PC9 from embedding | 0.440 | 0.336 | 0.345 |
| Explorer PC10 from embedding | -0.493 | -0.476 | -0.480 |
| Pitch, mean (Hz) from embedding | 0.754 | 0.699 | 0.733 |
| Pitch, variation from embedding | 0.552 | 0.500 | 0.504 |
| Pitch, 20th percentile (Hz) from embedding | 0.749 | 0.720 | 0.730 |
| Pitch, median (Hz) from embedding | 0.860 | 0.822 | 0.833 |
| Pitch, 80th percentile (Hz) from embedding | 0.664 | 0.610 | 0.637 |
| Pitch, 20–80 range (st) from embedding | 0.522 | 0.487 | 0.500 |
| Pitch, rising slope (st) from embedding | -0.193 | -0.227 | -0.210 |
| Pitch, rising slope variation (st) from embedding | -0.505 | -0.535 | -0.511 |
| Pitch, falling slope (st) from embedding | -0.166 | -0.206 | -0.199 |
| Pitch, falling slope variation (st) from embedding | -0.514 | -0.530 | -0.523 |
| Loudness, mean † from embedding | 0.655 | 0.447 | 0.405 |
| Loudness, variation from embedding | 0.734 | 0.473 | 0.482 |
| Loudness, 20th percentile † from embedding | 0.676 | 0.280 | 0.301 |
| Loudness, median † from embedding | 0.658 | 0.428 | 0.412 |
| Loudness, 80th percentile † from embedding | 0.662 | 0.468 | 0.412 |
| Loudness, 20–80 range † from embedding | 0.659 | 0.450 | 0.397 |
| Loudness, rising slope † from embedding | 0.539 | 0.433 | 0.347 |
| Loudness, rising slope variation † from embedding | 0.348 | 0.295 | 0.195 |
| Loudness, falling slope † from embedding | 0.606 | 0.460 | 0.390 |
| Loudness, falling slope variation † from embedding | 0.450 | 0.338 | 0.251 |
| Spectral flux, mean from embedding | 0.529 | 0.344 | 0.275 |
| Spectral flux, variation from embedding | 0.639 | 0.495 | 0.497 |
| MFCC 1, mean from embedding | 0.739 | 0.580 | 0.590 |
| MFCC 1, variation from embedding | 0.444 | 0.267 | 0.283 |
| MFCC 2, mean from embedding | 0.809 | 0.693 | 0.737 |
| MFCC 2, variation from embedding | -0.678 | -0.673 | -0.701 |
| MFCC 3, mean from embedding | 0.774 | 0.730 | 0.749 |
| MFCC 3, variation from embedding | -0.526 | -0.568 | -0.487 |
| MFCC 4, mean from embedding | 0.825 | 0.792 | 0.805 |
| MFCC 4, variation from embedding | -0.760 | -0.804 | -0.747 |
| Jitter, mean from embedding | 0.318 | 0.268 | 0.310 |
| Jitter, variation from embedding | -0.359 | -0.385 | -0.352 |
| Shimmer, mean (dB) from embedding | 0.642 | 0.523 | 0.574 |
| Shimmer, variation from embedding | 0.716 | 0.630 | 0.663 |
| Harmonics-to-noise, mean (dB) from embedding | 0.759 | 0.718 | 0.729 |
| Harmonics-to-noise, variation from embedding | 0.511 | 0.411 | 0.457 |
| H1–H2, mean (dB) from embedding | 0.560 | 0.531 | 0.527 |
| H1–H2, variation from embedding | -0.390 | -0.406 | -0.413 |
| H1–A3, mean (dB) from embedding | 0.761 | 0.685 | 0.712 |
| H1–A3, variation from embedding | 0.594 | 0.477 | 0.532 |
| F1, mean (Hz) from embedding | 0.554 | 0.518 | 0.534 |
| F1, variation from embedding | 0.583 | 0.534 | 0.570 |
| F1 bandwidth, mean (Hz) from embedding | 0.513 | 0.456 | 0.474 |
| F1 bandwidth, variation from embedding | 0.571 | 0.492 | 0.500 |
| F1 level re F0, mean (dB) from embedding | 0.666 | 0.557 | 0.582 |
| F1 level re F0, variation from embedding | 0.669 | 0.569 | 0.595 |
| F2, mean (Hz) from embedding | 0.516 | 0.502 | 0.513 |
| F2, variation from embedding | 0.459 | 0.383 | 0.435 |
| F2 bandwidth, mean (Hz) from embedding | 0.381 | 0.323 | 0.353 |
| F2 bandwidth, variation from embedding | 0.444 | 0.405 | 0.399 |
| F2 level re F0, mean (dB) from embedding | 0.713 | 0.581 | 0.611 |
| F2 level re F0, variation from embedding | 0.740 | 0.607 | 0.642 |
| F3, mean (Hz) from embedding | 0.552 | 0.543 | 0.552 |
| F3, variation from embedding | 0.443 | 0.374 | 0.425 |
| F3 bandwidth, mean (Hz) from embedding | 0.259 | 0.213 | 0.231 |
| F3 bandwidth, variation from embedding | 0.332 | 0.306 | 0.308 |
| F3 level re F0, mean (dB) from embedding | 0.707 | 0.575 | 0.604 |
| F3 level re F0, variation from embedding | 0.735 | 0.611 | 0.643 |
| Alpha ratio, voiced, mean (dB) from embedding | 0.761 | 0.683 | 0.736 |
| Alpha ratio, voiced, variation from embedding | 0.353 | 0.266 | 0.292 |
| Hammarberg index, voiced, mean from embedding | 0.766 | 0.718 | 0.729 |
| Hammarberg index, voiced, variation from embedding | 0.669 | 0.582 | 0.592 |
| Slope 0–500 Hz, voiced, mean from embedding | 0.838 | 0.692 | 0.705 |
| Slope 0–500 Hz, voiced, variation from embedding | 0.612 | 0.511 | 0.521 |
| Slope 500–1500 Hz, voiced, mean from embedding | 0.805 | 0.740 | 0.766 |
| Slope 500–1500 Hz, voiced, variation from embedding | 0.308 | 0.199 | 0.266 |
| Spectral flux, voiced, mean from embedding | 0.486 | 0.337 | 0.253 |
| Spectral flux, voiced, variation from embedding | 0.383 | 0.339 | 0.355 |
| MFCC 1, voiced, mean from embedding | 0.765 | 0.650 | 0.656 |
| MFCC 1, voiced, variation from embedding | 0.610 | 0.465 | 0.474 |
| MFCC 2, voiced, mean from embedding | 0.810 | 0.678 | 0.766 |
| MFCC 2, voiced, variation from embedding | -0.878 | -0.871 | -0.887 |
| MFCC 3, voiced, mean from embedding | 0.770 | 0.738 | 0.750 |
| MFCC 3, voiced, variation from embedding | -0.592 | -0.602 | -0.594 |
| MFCC 4, voiced, mean from embedding | 0.808 | 0.779 | 0.795 |
| MFCC 4, voiced, variation from embedding | -0.500 | -0.497 | -0.488 |
| Alpha ratio, unvoiced, mean (dB) from embedding | 0.658 | 0.583 | 0.588 |
| Hammarberg index, unvoiced, mean from embedding | 0.610 | 0.525 | 0.537 |
| Slope 0–500 Hz, unvoiced, mean from embedding | 0.822 | 0.509 | 0.575 |
| Slope 500–1500 Hz, unvoiced, mean from embedding | 0.770 | 0.577 | 0.563 |
| Spectral flux, unvoiced, mean from embedding | 0.489 | 0.404 | 0.291 |
| Loudness peaks per second from embedding | 0.623 | 0.283 | 0.315 |
| Voiced segments per second from embedding | 0.515 | 0.293 | 0.296 |
| Voiced segment length, mean (s) from embedding | 0.662 | 0.494 | 0.486 |
| Voiced segment length, SD (s) from embedding | 0.443 | 0.286 | 0.284 |
| Unvoiced segment length, mean (s) from embedding | 0.584 | 0.409 | 0.435 |
| Unvoiced segment length, SD (s) from embedding | 0.421 | 0.228 | 0.265 |
| Equivalent sound level (dB) † from embedding | 0.462 | 0.229 | 0.158 |
| Embedding PC1 from pc10+raw | 0.709 | 0.421 | 0.657 |
| Embedding PC2 from pc10+raw | 0.711 | 0.186 | 0.501 |
| Embedding PC3 from pc10+raw | 0.562 | 0.670 | 0.645 |
| Embedding PC4 from pc10+raw | 0.825 | 0.430 | 0.533 |
| Embedding PC5 from pc10+raw | 0.537 | 0.501 | 0.486 |
| Embedding PC6 from pc10+raw | 0.668 | 0.428 | 0.519 |
| Embedding PC7 from pc10+raw | 0.563 | 0.342 | 0.531 |
| Embedding PC8 from pc10+raw | 0.414 | 0.364 | 0.561 |
| Embedding PC9 from pc10+raw | 0.557 | 0.428 | 0.501 |
| Embedding PC10 from pc10+raw | 0.559 | 0.251 | 0.549 |
| Embedding PC11 from pc10+raw | 0.491 | 0.410 | 0.482 |
| Embedding PC12 from pc10+raw | 0.478 | 0.526 | 0.222 |
| Embedding PC13 from pc10+raw | 0.615 | 0.382 | 0.300 |
| Embedding PC14 from pc10+raw | 0.498 | 0.357 | 0.385 |
| Embedding PC15 from pc10+raw | 0.517 | 0.326 | 0.287 |
| Embedding PC16 from pc10+raw | 0.326 | 0.277 | 0.249 |
| Embedding PC17 from pc10+raw | 0.346 | 0.356 | 0.265 |
| Embedding PC18 from pc10+raw | 0.335 | 0.199 | 0.323 |
| Embedding PC19 from pc10+raw | 0.246 | 0.199 | 0.256 |
| Embedding PC20 from pc10+raw | 0.343 | 0.289 | 0.248 |

## wavlm-base-plus-middle

Mean of mean/std-pooled hidden layers 5–8.

NAP removed 6 directions in the full-data fit. The five outer folds used 4, 6, 6, 2, 4 directions.

Speaker identification uses cosine and averages both directions. Held-out galleries contained 171–172 paired speakers. The full gallery is descriptive. Microphone and room may be shared across a speaker’s readings.


| Method | Held-out rank-1 | Held-out MRR | Full-gallery rank-1 | Full-gallery MRR |
| --- | --- | --- | --- | --- |
| original | 0.903 | 0.928 | 0.856 | 0.886 |
| residual | 0.891 | 0.920 | 0.813 | 0.857 |
| nap | 0.967 | 0.980 | 0.925 | 0.949 |

#### Channel leakage · pooled

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.826 | 0.327 | 0.292 |
| Quality from embedding · snr_db | 0.846 | 0.312 | 0.294 |
| Quality from embedding · bandwidth_hz | 0.132 | 0.275 | -0.055 |
| Quality from embedding · noise_tilt_db_per_octave | 0.052 | 0.339 | -0.120 |
| Quality from embedding · clipping_fraction | -0.722 | 0.175 | -0.764 |
| Quality from embedding · dc_offset_fs | -0.692 | 0.302 | -0.717 |
| Quality from embedding · hum_50_db | -0.802 | 0.268 | -0.837 |
| Quality from embedding · hum_60_db | -0.091 | 0.486 | -0.172 |
| Quality from embedding · modulation_ratio_db | 0.419 | 0.225 | -0.020 |
| Quality from embedding · speech_level_dbfs | 0.090 | 0.278 | -0.015 |
| Quality from embedding · log2_original_rate_khz | -0.550 | 0.545 | -0.561 |
| Embedding PC1 from quality | 0.421 | -0.032 | -0.043 |
| Embedding PC2 from quality | 0.373 | 0.098 | 0.045 |
| Embedding PC3 from quality | 0.193 | 0.297 | -0.022 |
| Embedding PC4 from quality | -0.010 | -0.026 | -0.012 |
| Embedding PC5 from quality | 0.076 | 0.012 | -0.007 |
| Embedding PC6 from quality | 0.062 | -0.054 | -0.057 |
| Embedding PC7 from quality | 0.091 | -0.006 | -0.060 |
| Embedding PC8 from quality | 0.037 | 0.011 | -0.021 |
| Embedding PC9 from quality | 0.005 | -0.081 | -0.011 |
| Embedding PC10 from quality | -0.063 | -0.009 | -0.036 |
| Embedding PC11 from quality | 0.048 | 0.038 | -0.048 |
| Embedding PC12 from quality | 0.037 | 0.013 | -0.019 |
| Embedding PC13 from quality | -0.007 | 0.023 | -0.022 |
| Embedding PC14 from quality | -0.108 | -0.068 | -0.029 |
| Embedding PC15 from quality | -0.007 | 0.003 | 0.002 |
| Embedding PC16 from quality | -0.012 | -0.072 | 0.016 |
| Embedding PC17 from quality | -0.026 | -0.001 | -0.006 |
| Embedding PC18 from quality | 0.054 | -0.014 | 0.001 |
| Embedding PC19 from quality | 0.010 | 0.013 | -0.058 |
| Embedding PC20 from quality | -0.003 | -0.025 | -0.030 |

#### Channel leakage · grandfather

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.793 | 0.658 | 0.526 |
| Quality from embedding · snr_db | 0.826 | 0.668 | 0.558 |
| Quality from embedding · bandwidth_hz | 0.146 | 0.513 | 0.036 |
| Quality from embedding · noise_tilt_db_per_octave | 0.064 | 0.446 | -0.042 |
| Quality from embedding · clipping_fraction | -0.641 | 0.610 | -0.673 |
| Quality from embedding · dc_offset_fs | -0.562 | 0.373 | -0.579 |
| Quality from embedding · hum_50_db | -0.706 | 0.451 | -0.712 |
| Quality from embedding · hum_60_db | -0.170 | 0.528 | -0.213 |
| Quality from embedding · modulation_ratio_db | 0.419 | 0.760 | 0.328 |
| Quality from embedding · speech_level_dbfs | 0.025 | 0.437 | -0.031 |
| Quality from embedding · log2_original_rate_khz | -0.593 | 0.572 | -0.562 |
| Embedding PC1 from quality | 0.389 | 0.000 | 0.001 |
| Embedding PC2 from quality | 0.418 | 0.112 | 0.039 |
| Embedding PC3 from quality | 0.212 | 0.330 | 0.010 |
| Embedding PC4 from quality | -0.003 | 0.052 | -0.029 |
| Embedding PC5 from quality | 0.123 | 0.033 | 0.023 |
| Embedding PC6 from quality | 0.059 | -0.028 | -0.025 |
| Embedding PC7 from quality | 0.118 | 0.029 | -0.010 |
| Embedding PC8 from quality | 0.024 | 0.036 | 0.006 |
| Embedding PC9 from quality | 0.030 | 0.030 | 0.025 |
| Embedding PC10 from quality | -0.009 | -0.004 | 0.006 |
| Embedding PC11 from quality | 0.007 | 0.065 | 0.011 |
| Embedding PC12 from quality | 0.047 | 0.024 | -0.018 |
| Embedding PC13 from quality | 0.040 | 0.014 | -0.026 |
| Embedding PC14 from quality | 0.002 | 0.060 | 0.020 |
| Embedding PC15 from quality | -0.028 | 0.023 | -0.008 |
| Embedding PC16 from quality | -0.005 | 0.004 | 0.004 |
| Embedding PC17 from quality | -0.008 | -0.041 | -0.001 |
| Embedding PC18 from quality | 0.031 | 0.015 | 0.021 |
| Embedding PC19 from quality | 0.025 | 0.031 | -0.048 |
| Embedding PC20 from quality | 0.015 | 0.020 | -0.007 |

#### Channel leakage · rainbow

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.742 | 0.444 | 0.304 |
| Quality from embedding · snr_db | 0.758 | 0.447 | 0.306 |
| Quality from embedding · bandwidth_hz | 0.096 | 0.158 | -0.086 |
| Quality from embedding · noise_tilt_db_per_octave | -0.021 | 0.242 | -0.220 |
| Quality from embedding · clipping_fraction | -0.757 | -0.218 | -0.761 |
| Quality from embedding · dc_offset_fs | -0.628 | 0.092 | -0.632 |
| Quality from embedding · hum_50_db | -0.721 | 0.382 | -0.719 |
| Quality from embedding · hum_60_db | -0.340 | 0.397 | -0.388 |
| Quality from embedding · modulation_ratio_db | 0.217 | 0.621 | 0.064 |
| Quality from embedding · speech_level_dbfs | 0.065 | 0.186 | -0.014 |
| Quality from embedding · log2_original_rate_khz | -0.524 | 0.392 | -0.543 |
| Embedding PC1 from quality | 0.364 | -0.012 | -0.117 |
| Embedding PC2 from quality | 0.254 | 0.012 | -0.005 |
| Embedding PC3 from quality | 0.161 | 0.159 | -0.020 |
| Embedding PC4 from quality | -0.015 | 0.011 | -0.020 |
| Embedding PC5 from quality | 0.025 | -0.085 | -0.170 |
| Embedding PC6 from quality | 0.039 | -0.011 | -0.130 |
| Embedding PC7 from quality | -0.068 | -0.092 | -0.076 |
| Embedding PC8 from quality | 0.036 | -0.024 | -0.069 |
| Embedding PC9 from quality | -0.058 | -0.029 | -0.103 |
| Embedding PC10 from quality | -0.245 | -0.073 | -0.033 |
| Embedding PC11 from quality | 0.034 | 0.014 | -0.018 |
| Embedding PC12 from quality | 0.007 | 0.032 | -0.097 |
| Embedding PC13 from quality | -0.011 | 0.008 | -0.002 |
| Embedding PC14 from quality | -0.105 | -0.012 | 0.009 |
| Embedding PC15 from quality | -0.021 | -0.024 | -0.051 |
| Embedding PC16 from quality | -0.004 | 0.014 | -0.110 |
| Embedding PC17 from quality | -0.109 | -0.051 | -0.047 |
| Embedding PC18 from quality | -0.062 | -0.125 | -0.032 |
| Embedding PC19 from quality | -0.001 | -0.010 | -0.083 |
| Embedding PC20 from quality | 0.007 | -0.118 | -0.038 |


| Method | kNN-10 overlap with pc10 | kNN-10 overlap with pc10+raw | CCA canonical correlations with pc10 |
| --- | --- | --- | --- |
| original | 0.046 | 0.054 | 0.851, 0.773, 0.759, 0.678, 0.607, 0.572, 0.501, 0.425, 0.272, 0.171 |
| residual | 0.035 | 0.041 | 0.814, 0.704, 0.642, 0.591, 0.576, 0.505, 0.377, 0.363, 0.240, 0.164 |
| nap | 0.031 | 0.037 | 0.733, 0.691, 0.658, 0.585, 0.492, 0.389, 0.373, 0.244, 0.222, 0.162 |


| Acoustic comparison · held-out R² | original | residual | nap |
| --- | --- | --- | --- |
| Explorer PC1 from embedding | 0.383 | 0.373 | 0.303 |
| Explorer PC2 from embedding | 0.631 | 0.617 | 0.576 |
| Explorer PC3 from embedding | 0.426 | 0.402 | 0.407 |
| Explorer PC4 from embedding | 0.502 | 0.221 | 0.283 |
| Explorer PC5 from embedding | 0.312 | 0.190 | 0.247 |
| Explorer PC6 from embedding | 0.503 | 0.451 | 0.460 |
| Explorer PC7 from embedding | 0.443 | 0.396 | 0.414 |
| Explorer PC8 from embedding | 0.270 | 0.201 | 0.219 |
| Explorer PC9 from embedding | 0.060 | -0.020 | 0.002 |
| Explorer PC10 from embedding | -0.537 | -0.529 | -0.551 |
| Pitch, mean (Hz) from embedding | 0.554 | 0.512 | 0.549 |
| Pitch, variation from embedding | 0.421 | 0.402 | 0.341 |
| Pitch, 20th percentile (Hz) from embedding | 0.601 | 0.545 | 0.572 |
| Pitch, median (Hz) from embedding | 0.697 | 0.642 | 0.675 |
| Pitch, 80th percentile (Hz) from embedding | 0.460 | 0.408 | 0.458 |
| Pitch, 20–80 range (st) from embedding | 0.396 | 0.359 | 0.369 |
| Pitch, rising slope (st) from embedding | -0.241 | -0.212 | -0.273 |
| Pitch, rising slope variation (st) from embedding | -0.496 | -0.454 | -0.504 |
| Pitch, falling slope (st) from embedding | -0.181 | -0.207 | -0.220 |
| Pitch, falling slope variation (st) from embedding | -0.473 | -0.492 | -0.485 |
| Loudness, mean † from embedding | 0.463 | 0.330 | 0.371 |
| Loudness, variation from embedding | 0.663 | 0.397 | 0.445 |
| Loudness, 20th percentile † from embedding | 0.647 | 0.295 | 0.318 |
| Loudness, median † from embedding | 0.478 | 0.314 | 0.388 |
| Loudness, 80th percentile † from embedding | 0.465 | 0.347 | 0.370 |
| Loudness, 20–80 range † from embedding | 0.488 | 0.337 | 0.356 |
| Loudness, rising slope † from embedding | 0.312 | 0.300 | 0.237 |
| Loudness, rising slope variation † from embedding | 0.147 | 0.200 | 0.091 |
| Loudness, falling slope † from embedding | 0.401 | 0.353 | 0.309 |
| Loudness, falling slope variation † from embedding | 0.253 | 0.257 | 0.171 |
| Spectral flux, mean from embedding | 0.363 | 0.237 | 0.277 |
| Spectral flux, variation from embedding | 0.537 | 0.408 | 0.418 |
| MFCC 1, mean from embedding | 0.238 | 0.272 | 0.167 |
| MFCC 1, variation from embedding | 0.119 | 0.057 | -0.007 |
| MFCC 2, mean from embedding | 0.326 | 0.277 | 0.321 |
| MFCC 2, variation from embedding | -0.633 | -0.648 | -0.616 |
| MFCC 3, mean from embedding | 0.238 | 0.203 | 0.201 |
| MFCC 3, variation from embedding | -0.589 | -0.670 | -0.601 |
| MFCC 4, mean from embedding | 0.466 | 0.474 | 0.460 |
| MFCC 4, variation from embedding | -0.714 | -0.746 | -0.731 |
| Jitter, mean from embedding | 0.068 | 0.004 | 0.023 |
| Jitter, variation from embedding | -0.460 | -0.547 | -0.434 |
| Shimmer, mean (dB) from embedding | 0.432 | 0.335 | 0.353 |
| Shimmer, variation from embedding | 0.481 | 0.420 | 0.414 |
| Harmonics-to-noise, mean (dB) from embedding | 0.545 | 0.499 | 0.476 |
| Harmonics-to-noise, variation from embedding | 0.279 | 0.218 | 0.198 |
| H1–H2, mean (dB) from embedding | 0.039 | 0.010 | 0.007 |
| H1–H2, variation from embedding | -0.632 | -0.663 | -0.682 |
| H1–A3, mean (dB) from embedding | 0.333 | 0.321 | 0.310 |
| H1–A3, variation from embedding | 0.270 | 0.167 | 0.227 |
| F1, mean (Hz) from embedding | 0.071 | 0.060 | 0.043 |
| F1, variation from embedding | 0.277 | 0.206 | 0.233 |
| F1 bandwidth, mean (Hz) from embedding | 0.181 | 0.176 | 0.174 |
| F1 bandwidth, variation from embedding | 0.227 | 0.198 | 0.196 |
| F1 level re F0, mean (dB) from embedding | 0.519 | 0.421 | 0.442 |
| F1 level re F0, variation from embedding | 0.520 | 0.426 | 0.445 |
| F2, mean (Hz) from embedding | 0.108 | 0.103 | 0.098 |
| F2, variation from embedding | 0.145 | 0.104 | 0.116 |
| F2 bandwidth, mean (Hz) from embedding | 0.060 | 0.050 | 0.057 |
| F2 bandwidth, variation from embedding | 0.170 | 0.179 | 0.147 |
| F2 level re F0, mean (dB) from embedding | 0.584 | 0.479 | 0.503 |
| F2 level re F0, variation from embedding | 0.600 | 0.502 | 0.519 |
| F3, mean (Hz) from embedding | 0.162 | 0.159 | 0.148 |
| F3, variation from embedding | 0.036 | -0.028 | 0.016 |
| F3 bandwidth, mean (Hz) from embedding | -0.218 | -0.257 | -0.232 |
| F3 bandwidth, variation from embedding | -0.135 | -0.168 | -0.160 |
| F3 level re F0, mean (dB) from embedding | 0.574 | 0.475 | 0.496 |
| F3 level re F0, variation from embedding | 0.569 | 0.492 | 0.499 |
| Alpha ratio, voiced, mean (dB) from embedding | 0.368 | 0.349 | 0.344 |
| Alpha ratio, voiced, variation from embedding | 0.154 | 0.075 | 0.080 |
| Hammarberg index, voiced, mean from embedding | 0.372 | 0.390 | 0.354 |
| Hammarberg index, voiced, variation from embedding | 0.318 | 0.302 | 0.254 |
| Slope 0–500 Hz, voiced, mean from embedding | 0.447 | 0.404 | 0.367 |
| Slope 0–500 Hz, voiced, variation from embedding | 0.337 | 0.253 | 0.261 |
| Slope 500–1500 Hz, voiced, mean from embedding | 0.255 | 0.205 | 0.229 |
| Slope 500–1500 Hz, voiced, variation from embedding | -0.048 | -0.151 | -0.071 |
| Spectral flux, voiced, mean from embedding | 0.280 | 0.218 | 0.215 |
| Spectral flux, voiced, variation from embedding | 0.222 | 0.185 | 0.203 |
| MFCC 1, voiced, mean from embedding | 0.326 | 0.368 | 0.288 |
| MFCC 1, voiced, variation from embedding | 0.309 | 0.284 | 0.210 |
| MFCC 2, voiced, mean from embedding | 0.425 | 0.338 | 0.430 |
| MFCC 2, voiced, variation from embedding | -0.816 | -0.843 | -0.824 |
| MFCC 3, voiced, mean from embedding | 0.258 | 0.222 | 0.217 |
| MFCC 3, voiced, variation from embedding | -0.653 | -0.686 | -0.658 |
| MFCC 4, voiced, mean from embedding | 0.492 | 0.498 | 0.478 |
| MFCC 4, voiced, variation from embedding | -0.639 | -0.644 | -0.626 |
| Alpha ratio, unvoiced, mean (dB) from embedding | 0.311 | 0.333 | 0.253 |
| Hammarberg index, unvoiced, mean from embedding | 0.223 | 0.273 | 0.193 |
| Slope 0–500 Hz, unvoiced, mean from embedding | 0.629 | 0.397 | 0.442 |
| Slope 500–1500 Hz, unvoiced, mean from embedding | 0.404 | 0.200 | 0.190 |
| Spectral flux, unvoiced, mean from embedding | 0.275 | 0.264 | 0.185 |
| Loudness peaks per second from embedding | 0.617 | 0.239 | 0.311 |
| Voiced segments per second from embedding | 0.486 | 0.229 | 0.211 |
| Voiced segment length, mean (s) from embedding | 0.556 | 0.372 | 0.374 |
| Voiced segment length, SD (s) from embedding | 0.318 | 0.183 | 0.188 |
| Unvoiced segment length, mean (s) from embedding | 0.541 | 0.378 | 0.358 |
| Unvoiced segment length, SD (s) from embedding | 0.372 | 0.250 | 0.210 |
| Equivalent sound level (dB) † from embedding | 0.218 | 0.142 | 0.111 |
| Embedding PC1 from pc10+raw | 0.626 | 0.319 | 0.332 |
| Embedding PC2 from pc10+raw | 0.503 | 0.155 | 0.381 |
| Embedding PC3 from pc10+raw | 0.441 | 0.176 | 0.279 |
| Embedding PC4 from pc10+raw | 0.340 | 0.145 | 0.338 |
| Embedding PC5 from pc10+raw | 0.368 | 0.215 | 0.237 |
| Embedding PC6 from pc10+raw | 0.331 | 0.226 | 0.204 |
| Embedding PC7 from pc10+raw | 0.339 | 0.293 | 0.221 |
| Embedding PC8 from pc10+raw | 0.348 | 0.068 | 0.223 |
| Embedding PC9 from pc10+raw | 0.197 | 0.167 | 0.202 |
| Embedding PC10 from pc10+raw | 0.208 | 0.200 | 0.185 |
| Embedding PC11 from pc10+raw | 0.327 | 0.065 | 0.207 |
| Embedding PC12 from pc10+raw | 0.221 | 0.091 | 0.076 |
| Embedding PC13 from pc10+raw | 0.173 | 0.019 | 0.125 |
| Embedding PC14 from pc10+raw | 0.001 | 0.032 | 0.137 |
| Embedding PC15 from pc10+raw | 0.124 | 0.152 | 0.160 |
| Embedding PC16 from pc10+raw | 0.188 | 0.050 | -0.000 |
| Embedding PC17 from pc10+raw | 0.071 | 0.131 | 0.109 |
| Embedding PC18 from pc10+raw | 0.181 | 0.088 | 0.126 |
| Embedding PC19 from pc10+raw | 0.097 | 0.032 | -0.066 |
| Embedding PC20 from pc10+raw | 0.083 | 0.149 | 0.036 |

## wavlm-base-plus-late

Mean of mean/std-pooled hidden layers 9–12.

NAP removed 4 directions in the full-data fit. The five outer folds used 6, 2, 4, 2, 6 directions.

Speaker identification uses cosine and averages both directions. Held-out galleries contained 171–172 paired speakers. The full gallery is descriptive. Microphone and room may be shared across a speaker’s readings.


| Method | Held-out rank-1 | Held-out MRR | Full-gallery rank-1 | Full-gallery MRR |
| --- | --- | --- | --- | --- |
| original | 0.802 | 0.861 | 0.688 | 0.758 |
| residual | 0.733 | 0.808 | 0.588 | 0.671 |
| nap | 0.819 | 0.878 | 0.656 | 0.738 |

#### Channel leakage · pooled

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.815 | 0.222 | 0.195 |
| Quality from embedding · snr_db | 0.843 | 0.213 | 0.184 |
| Quality from embedding · bandwidth_hz | 0.133 | 0.263 | -0.026 |
| Quality from embedding · noise_tilt_db_per_octave | -0.070 | 0.358 | -0.225 |
| Quality from embedding · clipping_fraction | -0.968 | 0.063 | -0.972 |
| Quality from embedding · dc_offset_fs | -0.731 | 0.264 | -0.752 |
| Quality from embedding · hum_50_db | -0.853 | 0.337 | -0.872 |
| Quality from embedding · hum_60_db | -0.147 | 0.429 | -0.230 |
| Quality from embedding · modulation_ratio_db | 0.471 | 0.257 | 0.136 |
| Quality from embedding · speech_level_dbfs | -0.091 | 0.257 | -0.155 |
| Quality from embedding · log2_original_rate_khz | -0.702 | 0.504 | -0.724 |
| Embedding PC1 from quality | 0.455 | -0.033 | -0.059 |
| Embedding PC2 from quality | 0.372 | 0.001 | 0.072 |
| Embedding PC3 from quality | 0.183 | 0.249 | -0.001 |
| Embedding PC4 from quality | 0.013 | 0.099 | 0.023 |
| Embedding PC5 from quality | 0.090 | 0.018 | -0.009 |
| Embedding PC6 from quality | 0.068 | -0.012 | -0.006 |
| Embedding PC7 from quality | 0.066 | -0.029 | -0.019 |
| Embedding PC8 from quality | 0.045 | -0.032 | -0.018 |
| Embedding PC9 from quality | -0.006 | 0.025 | -0.026 |
| Embedding PC10 from quality | -0.004 | -0.083 | -0.052 |
| Embedding PC11 from quality | -0.009 | 0.016 | -0.005 |
| Embedding PC12 from quality | -0.011 | 0.014 | -0.030 |
| Embedding PC13 from quality | 0.022 | 0.014 | 0.004 |
| Embedding PC14 from quality | -0.037 | 0.038 | -0.035 |
| Embedding PC15 from quality | 0.024 | 0.018 | -0.039 |
| Embedding PC16 from quality | -0.063 | -0.002 | -0.005 |
| Embedding PC17 from quality | -0.011 | -0.002 | -0.008 |
| Embedding PC18 from quality | 0.016 | -0.013 | -0.034 |
| Embedding PC19 from quality | -0.035 | -0.060 | -0.019 |
| Embedding PC20 from quality | 0.018 | -0.055 | -0.055 |

#### Channel leakage · grandfather

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.799 | 0.779 | 0.644 |
| Quality from embedding · snr_db | 0.832 | 0.797 | 0.691 |
| Quality from embedding · bandwidth_hz | 0.081 | 0.584 | 0.023 |
| Quality from embedding · noise_tilt_db_per_octave | -0.215 | 0.474 | -0.263 |
| Quality from embedding · clipping_fraction | -0.845 | 0.560 | -0.809 |
| Quality from embedding · dc_offset_fs | -0.807 | 0.347 | -0.810 |
| Quality from embedding · hum_50_db | -0.824 | 0.490 | -0.800 |
| Quality from embedding · hum_60_db | -0.132 | 0.491 | -0.183 |
| Quality from embedding · modulation_ratio_db | 0.366 | 0.825 | 0.311 |
| Quality from embedding · speech_level_dbfs | -0.204 | 0.439 | -0.239 |
| Quality from embedding · log2_original_rate_khz | -0.555 | 0.566 | -0.551 |
| Embedding PC1 from quality | 0.289 | 0.002 | -0.003 |
| Embedding PC2 from quality | 0.571 | 0.036 | 0.051 |
| Embedding PC3 from quality | 0.209 | 0.295 | 0.032 |
| Embedding PC4 from quality | 0.009 | 0.139 | -0.002 |
| Embedding PC5 from quality | 0.157 | 0.015 | 0.012 |
| Embedding PC6 from quality | 0.033 | 0.003 | 0.007 |
| Embedding PC7 from quality | 0.045 | -0.015 | 0.025 |
| Embedding PC8 from quality | 0.085 | -0.014 | 0.022 |
| Embedding PC9 from quality | 0.033 | -0.008 | -0.029 |
| Embedding PC10 from quality | 0.029 | 0.108 | 0.047 |
| Embedding PC11 from quality | -0.002 | 0.021 | -0.011 |
| Embedding PC12 from quality | 0.039 | 0.035 | -0.011 |
| Embedding PC13 from quality | -0.001 | 0.007 | 0.005 |
| Embedding PC14 from quality | -0.017 | 0.038 | -0.030 |
| Embedding PC15 from quality | 0.019 | 0.034 | -0.015 |
| Embedding PC16 from quality | -0.009 | 0.068 | 0.018 |
| Embedding PC17 from quality | -0.045 | 0.019 | 0.006 |
| Embedding PC18 from quality | 0.021 | -0.009 | 0.019 |
| Embedding PC19 from quality | -0.020 | -0.004 | -0.049 |
| Embedding PC20 from quality | 0.047 | -0.024 | 0.004 |

#### Channel leakage · rainbow

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.730 | 0.579 | 0.426 |
| Quality from embedding · snr_db | 0.767 | 0.610 | 0.457 |
| Quality from embedding · bandwidth_hz | 0.055 | 0.232 | -0.040 |
| Quality from embedding · noise_tilt_db_per_octave | -0.175 | 0.302 | -0.287 |
| Quality from embedding · clipping_fraction | -1.247 | -0.288 | -1.241 |
| Quality from embedding · dc_offset_fs | -0.783 | 0.040 | -0.803 |
| Quality from embedding · hum_50_db | -0.743 | 0.390 | -0.731 |
| Quality from embedding · hum_60_db | -0.412 | 0.383 | -0.463 |
| Quality from embedding · modulation_ratio_db | 0.224 | 0.724 | 0.153 |
| Quality from embedding · speech_level_dbfs | -0.178 | 0.088 | -0.240 |
| Quality from embedding · log2_original_rate_khz | -0.695 | 0.351 | -0.689 |
| Embedding PC1 from quality | 0.331 | -0.016 | -0.126 |
| Embedding PC2 from quality | 0.311 | -0.099 | 0.012 |
| Embedding PC3 from quality | 0.129 | 0.164 | -0.009 |
| Embedding PC4 from quality | -0.011 | 0.046 | -0.098 |
| Embedding PC5 from quality | 0.049 | -0.088 | -0.008 |
| Embedding PC6 from quality | -0.049 | 0.027 | -0.095 |
| Embedding PC7 from quality | 0.021 | -0.056 | -0.057 |
| Embedding PC8 from quality | -0.027 | -0.035 | -0.020 |
| Embedding PC9 from quality | -0.045 | 0.042 | -0.022 |
| Embedding PC10 from quality | 0.017 | -0.048 | -0.095 |
| Embedding PC11 from quality | -0.155 | -0.034 | -0.024 |
| Embedding PC12 from quality | -0.039 | 0.026 | -0.001 |
| Embedding PC13 from quality | 0.004 | -0.018 | -0.085 |
| Embedding PC14 from quality | -0.093 | -0.038 | -0.093 |
| Embedding PC15 from quality | -0.038 | 0.037 | -0.043 |
| Embedding PC16 from quality | -0.013 | -0.007 | -0.022 |
| Embedding PC17 from quality | -0.001 | -0.041 | -0.058 |
| Embedding PC18 from quality | -0.038 | -0.010 | -0.047 |
| Embedding PC19 from quality | -0.077 | -0.070 | -0.057 |
| Embedding PC20 from quality | -0.074 | -0.067 | -0.005 |


| Method | kNN-10 overlap with pc10 | kNN-10 overlap with pc10+raw | CCA canonical correlations with pc10 |
| --- | --- | --- | --- |
| original | 0.037 | 0.045 | 0.849, 0.753, 0.731, 0.632, 0.579, 0.497, 0.370, 0.332, 0.180, 0.135 |
| residual | 0.030 | 0.036 | 0.762, 0.624, 0.605, 0.553, 0.535, 0.398, 0.321, 0.311, 0.147, 0.091 |
| nap | 0.028 | 0.034 | 0.693, 0.659, 0.623, 0.525, 0.489, 0.395, 0.324, 0.295, 0.266, 0.145 |


| Acoustic comparison · held-out R² | original | residual | nap |
| --- | --- | --- | --- |
| Explorer PC1 from embedding | 0.083 | 0.238 | 0.075 |
| Explorer PC2 from embedding | 0.436 | 0.413 | 0.410 |
| Explorer PC3 from embedding | 0.170 | 0.088 | 0.125 |
| Explorer PC4 from embedding | 0.370 | 0.072 | 0.142 |
| Explorer PC5 from embedding | -0.017 | -0.090 | -0.055 |
| Explorer PC6 from embedding | 0.172 | 0.139 | 0.119 |
| Explorer PC7 from embedding | 0.201 | 0.151 | 0.160 |
| Explorer PC8 from embedding | 0.012 | -0.124 | -0.055 |
| Explorer PC9 from embedding | -0.315 | -0.368 | -0.313 |
| Explorer PC10 from embedding | -0.771 | -0.746 | -0.779 |
| Pitch, mean (Hz) from embedding | 0.252 | 0.231 | 0.261 |
| Pitch, variation from embedding | 0.184 | 0.161 | 0.170 |
| Pitch, 20th percentile (Hz) from embedding | 0.290 | 0.236 | 0.273 |
| Pitch, median (Hz) from embedding | 0.424 | 0.388 | 0.422 |
| Pitch, 80th percentile (Hz) from embedding | 0.237 | 0.205 | 0.252 |
| Pitch, 20–80 range (st) from embedding | 0.178 | 0.148 | 0.173 |
| Pitch, rising slope (st) from embedding | -0.401 | -0.369 | -0.365 |
| Pitch, rising slope variation (st) from embedding | -0.628 | -0.607 | -0.582 |
| Pitch, falling slope (st) from embedding | -0.342 | -0.396 | -0.347 |
| Pitch, falling slope variation (st) from embedding | -0.550 | -0.608 | -0.556 |
| Loudness, mean † from embedding | 0.368 | 0.180 | 0.273 |
| Loudness, variation from embedding | 0.623 | 0.231 | 0.340 |
| Loudness, 20th percentile † from embedding | 0.646 | 0.170 | 0.254 |
| Loudness, median † from embedding | 0.385 | 0.144 | 0.274 |
| Loudness, 80th percentile † from embedding | 0.360 | 0.215 | 0.270 |
| Loudness, 20–80 range † from embedding | 0.362 | 0.211 | 0.244 |
| Loudness, rising slope † from embedding | 0.205 | 0.167 | 0.143 |
| Loudness, rising slope variation † from embedding | 0.027 | 0.064 | -0.007 |
| Loudness, falling slope † from embedding | 0.255 | 0.200 | 0.169 |
| Loudness, falling slope variation † from embedding | 0.180 | 0.200 | 0.123 |
| Spectral flux, mean from embedding | 0.235 | 0.063 | 0.143 |
| Spectral flux, variation from embedding | 0.413 | 0.179 | 0.224 |
| MFCC 1, mean from embedding | -0.106 | 0.041 | -0.129 |
| MFCC 1, variation from embedding | -0.172 | -0.183 | -0.268 |
| MFCC 2, mean from embedding | -0.015 | -0.014 | 0.024 |
| MFCC 2, variation from embedding | -0.868 | -0.860 | -0.846 |
| MFCC 3, mean from embedding | -0.274 | -0.228 | -0.277 |
| MFCC 3, variation from embedding | -0.801 | -0.823 | -0.809 |
| MFCC 4, mean from embedding | 0.044 | 0.052 | 0.057 |
| MFCC 4, variation from embedding | -0.988 | -0.977 | -0.978 |
| Jitter, mean from embedding | -0.213 | -0.208 | -0.221 |
| Jitter, variation from embedding | -0.696 | -0.790 | -0.678 |
| Shimmer, mean (dB) from embedding | 0.297 | 0.211 | 0.255 |
| Shimmer, variation from embedding | 0.341 | 0.296 | 0.296 |
| Harmonics-to-noise, mean (dB) from embedding | 0.324 | 0.295 | 0.311 |
| Harmonics-to-noise, variation from embedding | 0.055 | 0.027 | 0.049 |
| H1–H2, mean (dB) from embedding | -0.270 | -0.284 | -0.258 |
| H1–H2, variation from embedding | -0.679 | -0.664 | -0.706 |
| H1–A3, mean (dB) from embedding | -0.017 | 0.142 | 0.004 |
| H1–A3, variation from embedding | -0.055 | -0.015 | -0.070 |
| F1, mean (Hz) from embedding | -0.310 | -0.318 | -0.292 |
| F1, variation from embedding | -0.003 | 0.020 | 0.002 |
| F1 bandwidth, mean (Hz) from embedding | -0.244 | -0.160 | -0.213 |
| F1 bandwidth, variation from embedding | 0.012 | 0.076 | 0.032 |
| F1 level re F0, mean (dB) from embedding | 0.464 | 0.324 | 0.365 |
| F1 level re F0, variation from embedding | 0.460 | 0.326 | 0.377 |
| F2, mean (Hz) from embedding | -0.261 | -0.258 | -0.254 |
| F2, variation from embedding | -0.166 | -0.170 | -0.178 |
| F2 bandwidth, mean (Hz) from embedding | -0.247 | -0.179 | -0.225 |
| F2 bandwidth, variation from embedding | -0.182 | -0.072 | -0.157 |
| F2 level re F0, mean (dB) from embedding | 0.494 | 0.378 | 0.404 |
| F2 level re F0, variation from embedding | 0.485 | 0.384 | 0.415 |
| F3, mean (Hz) from embedding | -0.137 | -0.093 | -0.137 |
| F3, variation from embedding | -0.187 | -0.275 | -0.202 |
| F3 bandwidth, mean (Hz) from embedding | -0.508 | -0.571 | -0.517 |
| F3 bandwidth, variation from embedding | -0.454 | -0.495 | -0.466 |
| F3 level re F0, mean (dB) from embedding | 0.481 | 0.381 | 0.399 |
| F3 level re F0, variation from embedding | 0.431 | 0.382 | 0.384 |
| Alpha ratio, voiced, mean (dB) from embedding | 0.082 | 0.201 | 0.097 |
| Alpha ratio, voiced, variation from embedding | -0.114 | -0.097 | -0.159 |
| Hammarberg index, voiced, mean from embedding | 0.051 | 0.228 | 0.068 |
| Hammarberg index, voiced, variation from embedding | 0.014 | 0.119 | -0.007 |
| Slope 0–500 Hz, voiced, mean from embedding | 0.119 | 0.057 | 0.048 |
| Slope 0–500 Hz, voiced, variation from embedding | 0.030 | -0.032 | -0.008 |
| Slope 500–1500 Hz, voiced, mean from embedding | -0.282 | -0.175 | -0.253 |
| Slope 500–1500 Hz, voiced, variation from embedding | -0.432 | -0.373 | -0.428 |
| Spectral flux, voiced, mean from embedding | 0.092 | 0.022 | 0.033 |
| Spectral flux, voiced, variation from embedding | 0.117 | 0.100 | 0.114 |
| MFCC 1, voiced, mean from embedding | -0.035 | 0.162 | -0.021 |
| MFCC 1, voiced, variation from embedding | 0.011 | 0.082 | -0.024 |
| MFCC 2, voiced, mean from embedding | 0.079 | 0.031 | 0.111 |
| MFCC 2, voiced, variation from embedding | -0.919 | -0.939 | -0.889 |
| MFCC 3, voiced, mean from embedding | -0.278 | -0.240 | -0.270 |
| MFCC 3, voiced, variation from embedding | -0.906 | -0.937 | -0.856 |
| MFCC 4, voiced, mean from embedding | 0.014 | 0.050 | 0.028 |
| MFCC 4, voiced, variation from embedding | -0.752 | -0.863 | -0.797 |
| Alpha ratio, unvoiced, mean (dB) from embedding | 0.122 | 0.200 | 0.082 |
| Hammarberg index, unvoiced, mean from embedding | 0.014 | 0.125 | -0.004 |
| Slope 0–500 Hz, unvoiced, mean from embedding | 0.538 | 0.263 | 0.338 |
| Slope 500–1500 Hz, unvoiced, mean from embedding | 0.158 | 0.016 | -0.019 |
| Spectral flux, unvoiced, mean from embedding | 0.153 | 0.045 | 0.051 |
| Loudness peaks per second from embedding | 0.535 | 0.061 | 0.192 |
| Voiced segments per second from embedding | 0.372 | 0.150 | 0.148 |
| Voiced segment length, mean (s) from embedding | 0.455 | 0.327 | 0.358 |
| Voiced segment length, SD (s) from embedding | 0.342 | 0.251 | 0.259 |
| Unvoiced segment length, mean (s) from embedding | 0.465 | 0.259 | 0.237 |
| Unvoiced segment length, SD (s) from embedding | 0.382 | 0.173 | 0.188 |
| Equivalent sound level (dB) † from embedding | 0.055 | 0.019 | -0.050 |
| Embedding PC1 from pc10+raw | 0.564 | 0.302 | 0.196 |
| Embedding PC2 from pc10+raw | 0.534 | 0.178 | 0.370 |
| Embedding PC3 from pc10+raw | 0.399 | 0.178 | 0.314 |
| Embedding PC4 from pc10+raw | 0.296 | 0.108 | 0.268 |
| Embedding PC5 from pc10+raw | 0.308 | 0.231 | 0.260 |
| Embedding PC6 from pc10+raw | 0.391 | 0.235 | 0.212 |
| Embedding PC7 from pc10+raw | 0.250 | 0.067 | 0.147 |
| Embedding PC8 from pc10+raw | 0.298 | 0.045 | 0.175 |
| Embedding PC9 from pc10+raw | 0.146 | 0.136 | 0.218 |
| Embedding PC10 from pc10+raw | 0.260 | 0.134 | 0.096 |
| Embedding PC11 from pc10+raw | 0.145 | 0.096 | 0.153 |
| Embedding PC12 from pc10+raw | 0.125 | 0.140 | 0.129 |
| Embedding PC13 from pc10+raw | 0.152 | 0.119 | 0.079 |
| Embedding PC14 from pc10+raw | 0.114 | 0.027 | 0.065 |
| Embedding PC15 from pc10+raw | 0.125 | 0.059 | 0.086 |
| Embedding PC16 from pc10+raw | 0.045 | -0.011 | 0.033 |
| Embedding PC17 from pc10+raw | 0.027 | -0.003 | 0.000 |
| Embedding PC18 from pc10+raw | -0.019 | -0.036 | -0.080 |
| Embedding PC19 from pc10+raw | -0.004 | 0.017 | 0.101 |
| Embedding PC20 from pc10+raw | -0.002 | -0.060 | -0.013 |

## wavlm-base-plus-sv

Speaker embedding head.

NAP removed 2 directions in the full-data fit. The five outer folds used 0, 0, 0, 0, 0 directions.

Speaker identification uses cosine and averages both directions. Held-out galleries contained 171–172 paired speakers. The full gallery is descriptive. Microphone and room may be shared across a speaker’s readings.


| Method | Held-out rank-1 | Held-out MRR | Full-gallery rank-1 | Full-gallery MRR |
| --- | --- | --- | --- | --- |
| original | 0.972 | 0.983 | 0.937 | 0.958 |
| residual | 0.928 | 0.952 | 0.865 | 0.904 |
| nap | 0.972 | 0.983 | 0.925 | 0.950 |

#### Channel leakage · pooled

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.259 | 0.075 | 0.259 |
| Quality from embedding · snr_db | 0.282 | 0.069 | 0.282 |
| Quality from embedding · bandwidth_hz | 0.027 | 0.126 | 0.027 |
| Quality from embedding · noise_tilt_db_per_octave | -0.363 | 0.118 | -0.363 |
| Quality from embedding · clipping_fraction | -0.505 | 0.044 | -0.505 |
| Quality from embedding · dc_offset_fs | -0.491 | 0.283 | -0.491 |
| Quality from embedding · hum_50_db | -0.480 | 0.146 | -0.480 |
| Quality from embedding · hum_60_db | -0.339 | 0.319 | -0.339 |
| Quality from embedding · modulation_ratio_db | 0.055 | -0.034 | 0.055 |
| Quality from embedding · speech_level_dbfs | -0.296 | 0.046 | -0.296 |
| Quality from embedding · log2_original_rate_khz | -0.409 | 0.279 | -0.409 |
| Embedding PC1 from quality | -0.028 | 0.119 | -0.028 |
| Embedding PC2 from quality | 0.024 | 0.046 | 0.024 |
| Embedding PC3 from quality | -0.038 | 0.028 | -0.038 |
| Embedding PC4 from quality | -0.050 | -0.012 | -0.050 |
| Embedding PC5 from quality | -0.024 | -0.038 | -0.024 |
| Embedding PC6 from quality | -0.039 | -0.012 | -0.039 |
| Embedding PC7 from quality | -0.021 | 0.007 | -0.021 |
| Embedding PC8 from quality | -0.003 | 0.069 | -0.003 |
| Embedding PC9 from quality | -0.132 | -0.115 | -0.132 |
| Embedding PC10 from quality | -0.024 | 0.032 | -0.024 |
| Embedding PC11 from quality | 0.012 | -0.017 | 0.012 |
| Embedding PC12 from quality | -0.042 | -0.060 | -0.042 |
| Embedding PC13 from quality | -0.069 | -0.067 | -0.069 |
| Embedding PC14 from quality | -0.047 | -0.047 | -0.047 |
| Embedding PC15 from quality | -0.042 | 0.013 | -0.042 |
| Embedding PC16 from quality | -0.016 | -0.014 | -0.016 |
| Embedding PC17 from quality | -0.000 | 0.030 | -0.000 |
| Embedding PC18 from quality | -0.016 | 0.016 | -0.016 |
| Embedding PC19 from quality | -0.032 | -0.055 | -0.032 |
| Embedding PC20 from quality | -0.066 | -0.043 | -0.066 |

#### Channel leakage · grandfather

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.213 | 0.042 | 0.213 |
| Quality from embedding · snr_db | 0.233 | 0.043 | 0.233 |
| Quality from embedding · bandwidth_hz | -0.023 | 0.135 | -0.023 |
| Quality from embedding · noise_tilt_db_per_octave | -0.308 | 0.135 | -0.308 |
| Quality from embedding · clipping_fraction | -0.479 | 0.324 | -0.479 |
| Quality from embedding · dc_offset_fs | -0.535 | 0.246 | -0.535 |
| Quality from embedding · hum_50_db | -0.498 | 0.201 | -0.498 |
| Quality from embedding · hum_60_db | -0.314 | 0.359 | -0.314 |
| Quality from embedding · modulation_ratio_db | 0.198 | 0.062 | 0.198 |
| Quality from embedding · speech_level_dbfs | -0.319 | -0.012 | -0.319 |
| Quality from embedding · log2_original_rate_khz | -0.433 | 0.306 | -0.433 |
| Embedding PC1 from quality | -0.044 | 0.134 | -0.044 |
| Embedding PC2 from quality | 0.031 | 0.099 | 0.031 |
| Embedding PC3 from quality | -0.023 | 0.063 | -0.023 |
| Embedding PC4 from quality | -0.004 | 0.031 | -0.004 |
| Embedding PC5 from quality | -0.018 | -0.045 | -0.018 |
| Embedding PC6 from quality | -0.019 | 0.024 | -0.019 |
| Embedding PC7 from quality | -0.039 | -0.007 | -0.039 |
| Embedding PC8 from quality | 0.014 | 0.102 | 0.014 |
| Embedding PC9 from quality | -0.061 | -0.043 | -0.061 |
| Embedding PC10 from quality | -0.022 | 0.033 | -0.022 |
| Embedding PC11 from quality | 0.025 | 0.003 | 0.025 |
| Embedding PC12 from quality | -0.015 | -0.020 | -0.015 |
| Embedding PC13 from quality | -0.013 | -0.012 | -0.013 |
| Embedding PC14 from quality | -0.066 | -0.055 | -0.066 |
| Embedding PC15 from quality | -0.021 | 0.025 | -0.021 |
| Embedding PC16 from quality | 0.001 | -0.007 | 0.001 |
| Embedding PC17 from quality | -0.006 | 0.023 | -0.006 |
| Embedding PC18 from quality | 0.004 | 0.014 | 0.004 |
| Embedding PC19 from quality | -0.013 | -0.009 | -0.013 |
| Embedding PC20 from quality | -0.034 | -0.015 | -0.034 |

#### Channel leakage · rainbow

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.046 | -0.036 | 0.046 |
| Quality from embedding · snr_db | 0.073 | -0.022 | 0.073 |
| Quality from embedding · bandwidth_hz | -0.209 | -0.080 | -0.209 |
| Quality from embedding · noise_tilt_db_per_octave | -0.549 | 0.036 | -0.549 |
| Quality from embedding · clipping_fraction | -0.795 | -0.377 | -0.795 |
| Quality from embedding · dc_offset_fs | -0.496 | 0.187 | -0.496 |
| Quality from embedding · hum_50_db | -0.490 | 0.253 | -0.490 |
| Quality from embedding · hum_60_db | -0.506 | 0.216 | -0.506 |
| Quality from embedding · modulation_ratio_db | -0.220 | 0.105 | -0.220 |
| Quality from embedding · speech_level_dbfs | -0.370 | -0.067 | -0.370 |
| Quality from embedding · log2_original_rate_khz | -0.628 | 0.096 | -0.628 |
| Embedding PC1 from quality | 0.008 | 0.149 | 0.008 |
| Embedding PC2 from quality | -0.011 | 0.040 | -0.011 |
| Embedding PC3 from quality | -0.021 | 0.006 | -0.021 |
| Embedding PC4 from quality | -0.147 | -0.078 | -0.147 |
| Embedding PC5 from quality | -0.037 | -0.032 | -0.037 |
| Embedding PC6 from quality | -0.106 | -0.064 | -0.106 |
| Embedding PC7 from quality | -0.026 | 0.021 | -0.026 |
| Embedding PC8 from quality | -0.015 | 0.039 | -0.015 |
| Embedding PC9 from quality | -0.185 | -0.157 | -0.185 |
| Embedding PC10 from quality | -0.119 | 0.012 | -0.119 |
| Embedding PC11 from quality | -0.007 | -0.013 | -0.007 |
| Embedding PC12 from quality | -0.088 | -0.138 | -0.088 |
| Embedding PC13 from quality | -0.100 | -0.061 | -0.100 |
| Embedding PC14 from quality | -0.150 | -0.159 | -0.150 |
| Embedding PC15 from quality | -0.055 | 0.020 | -0.055 |
| Embedding PC16 from quality | -0.043 | -0.024 | -0.043 |
| Embedding PC17 from quality | -0.009 | 0.018 | -0.009 |
| Embedding PC18 from quality | 0.000 | 0.010 | 0.000 |
| Embedding PC19 from quality | -0.045 | -0.046 | -0.045 |
| Embedding PC20 from quality | -0.069 | -0.033 | -0.069 |


| Method | kNN-10 overlap with pc10 | kNN-10 overlap with pc10+raw | CCA canonical correlations with pc10 |
| --- | --- | --- | --- |
| original | 0.024 | 0.026 | 0.785, 0.562, 0.501, 0.450, 0.394, 0.378, 0.332, 0.212, 0.170, 0.163 |
| residual | 0.023 | 0.023 | 0.765, 0.537, 0.447, 0.372, 0.361, 0.299, 0.235, 0.192, 0.173, 0.125 |
| nap | 0.023 | 0.025 | 0.774, 0.567, 0.450, 0.393, 0.348, 0.291, 0.219, 0.174, 0.149, 0.141 |


| Acoustic comparison · held-out R² | original | residual | nap |
| --- | --- | --- | --- |
| Explorer PC1 from embedding | -0.048 | -0.027 | -0.048 |
| Explorer PC2 from embedding | 0.245 | 0.216 | 0.245 |
| Explorer PC3 from embedding | 0.196 | 0.147 | 0.196 |
| Explorer PC4 from embedding | 0.103 | -0.136 | 0.103 |
| Explorer PC5 from embedding | -0.018 | -0.134 | -0.018 |
| Explorer PC6 from embedding | 0.248 | 0.188 | 0.248 |
| Explorer PC7 from embedding | 0.106 | 0.049 | 0.106 |
| Explorer PC8 from embedding | -0.092 | -0.161 | -0.092 |
| Explorer PC9 from embedding | 0.011 | -0.077 | 0.011 |
| Explorer PC10 from embedding | -0.357 | -0.352 | -0.357 |
| Pitch, mean (Hz) from embedding | 0.369 | 0.317 | 0.369 |
| Pitch, variation from embedding | 0.042 | 0.010 | 0.042 |
| Pitch, 20th percentile (Hz) from embedding | 0.552 | 0.500 | 0.552 |
| Pitch, median (Hz) from embedding | 0.558 | 0.516 | 0.558 |
| Pitch, 80th percentile (Hz) from embedding | 0.220 | 0.192 | 0.220 |
| Pitch, 20–80 range (st) from embedding | -0.055 | -0.019 | -0.055 |
| Pitch, rising slope (st) from embedding | -0.329 | -0.366 | -0.329 |
| Pitch, rising slope variation (st) from embedding | -0.445 | -0.449 | -0.445 |
| Pitch, falling slope (st) from embedding | -0.296 | -0.312 | -0.296 |
| Pitch, falling slope variation (st) from embedding | -0.388 | -0.391 | -0.388 |
| Loudness, mean † from embedding | 0.044 | 0.046 | 0.044 |
| Loudness, variation from embedding | 0.199 | -0.113 | 0.199 |
| Loudness, 20th percentile † from embedding | 0.198 | -0.075 | 0.198 |
| Loudness, median † from embedding | -0.027 | -0.088 | -0.027 |
| Loudness, 80th percentile † from embedding | 0.057 | 0.104 | 0.057 |
| Loudness, 20–80 range † from embedding | 0.059 | 0.112 | 0.059 |
| Loudness, rising slope † from embedding | -0.068 | 0.035 | -0.068 |
| Loudness, rising slope variation † from embedding | -0.179 | -0.064 | -0.179 |
| Loudness, falling slope † from embedding | 0.009 | 0.058 | 0.009 |
| Loudness, falling slope variation † from embedding | -0.110 | -0.081 | -0.110 |
| Spectral flux, mean from embedding | 0.014 | 0.032 | 0.014 |
| Spectral flux, variation from embedding | 0.022 | -0.154 | 0.022 |
| MFCC 1, mean from embedding | -0.183 | -0.109 | -0.183 |
| MFCC 1, variation from embedding | -0.186 | -0.163 | -0.186 |
| MFCC 2, mean from embedding | -0.024 | -0.031 | -0.024 |
| MFCC 2, variation from embedding | -0.577 | -0.549 | -0.577 |
| MFCC 3, mean from embedding | 0.051 | 0.019 | 0.051 |
| MFCC 3, variation from embedding | -0.492 | -0.535 | -0.492 |
| MFCC 4, mean from embedding | 0.153 | 0.132 | 0.153 |
| MFCC 4, variation from embedding | -0.480 | -0.512 | -0.480 |
| Jitter, mean from embedding | -0.344 | -0.328 | -0.344 |
| Jitter, variation from embedding | -0.442 | -0.426 | -0.442 |
| Shimmer, mean (dB) from embedding | -0.085 | -0.102 | -0.085 |
| Shimmer, variation from embedding | -0.067 | -0.038 | -0.067 |
| Harmonics-to-noise, mean (dB) from embedding | 0.167 | 0.190 | 0.167 |
| Harmonics-to-noise, variation from embedding | -0.104 | -0.102 | -0.104 |
| H1–H2, mean (dB) from embedding | 0.011 | -0.048 | 0.011 |
| H1–H2, variation from embedding | -0.432 | -0.467 | -0.432 |
| H1–A3, mean (dB) from embedding | 0.060 | 0.048 | 0.060 |
| H1–A3, variation from embedding | 0.008 | -0.017 | 0.008 |
| F1, mean (Hz) from embedding | -0.012 | -0.023 | -0.012 |
| F1, variation from embedding | 0.042 | 0.045 | 0.042 |
| F1 bandwidth, mean (Hz) from embedding | -0.138 | -0.158 | -0.138 |
| F1 bandwidth, variation from embedding | -0.130 | -0.154 | -0.130 |
| F1 level re F0, mean (dB) from embedding | 0.087 | 0.023 | 0.087 |
| F1 level re F0, variation from embedding | 0.084 | 0.024 | 0.084 |
| F2, mean (Hz) from embedding | 0.030 | 0.043 | 0.030 |
| F2, variation from embedding | 0.039 | 0.049 | 0.039 |
| F2 bandwidth, mean (Hz) from embedding | -0.106 | -0.148 | -0.106 |
| F2 bandwidth, variation from embedding | -0.126 | -0.124 | -0.126 |
| F2 level re F0, mean (dB) from embedding | 0.205 | 0.143 | 0.205 |
| F2 level re F0, variation from embedding | 0.225 | 0.158 | 0.225 |
| F3, mean (Hz) from embedding | 0.051 | 0.058 | 0.051 |
| F3, variation from embedding | 0.060 | -0.003 | 0.060 |
| F3 bandwidth, mean (Hz) from embedding | -0.186 | -0.254 | -0.186 |
| F3 bandwidth, variation from embedding | 0.112 | 0.089 | 0.112 |
| F3 level re F0, mean (dB) from embedding | 0.227 | 0.161 | 0.227 |
| F3 level re F0, variation from embedding | 0.240 | 0.185 | 0.240 |
| Alpha ratio, voiced, mean (dB) from embedding | -0.047 | -0.030 | -0.047 |
| Alpha ratio, voiced, variation from embedding | -0.175 | -0.183 | -0.175 |
| Hammarberg index, voiced, mean from embedding | -0.049 | -0.012 | -0.049 |
| Hammarberg index, voiced, variation from embedding | -0.141 | -0.103 | -0.141 |
| Slope 0–500 Hz, voiced, mean from embedding | 0.048 | -0.008 | 0.048 |
| Slope 0–500 Hz, voiced, variation from embedding | -0.040 | -0.163 | -0.040 |
| Slope 500–1500 Hz, voiced, mean from embedding | -0.189 | -0.174 | -0.189 |
| Slope 500–1500 Hz, voiced, variation from embedding | -0.259 | -0.276 | -0.259 |
| Spectral flux, voiced, mean from embedding | 0.019 | 0.081 | 0.019 |
| Spectral flux, voiced, variation from embedding | -0.187 | -0.229 | -0.187 |
| MFCC 1, voiced, mean from embedding | -0.079 | -0.053 | -0.079 |
| MFCC 1, voiced, variation from embedding | -0.139 | -0.142 | -0.139 |
| MFCC 2, voiced, mean from embedding | 0.118 | 0.084 | 0.118 |
| MFCC 2, voiced, variation from embedding | -0.493 | -0.503 | -0.493 |
| MFCC 3, voiced, mean from embedding | 0.113 | 0.064 | 0.113 |
| MFCC 3, voiced, variation from embedding | -0.525 | -0.569 | -0.525 |
| MFCC 4, voiced, mean from embedding | 0.248 | 0.265 | 0.248 |
| MFCC 4, voiced, variation from embedding | -0.347 | -0.360 | -0.347 |
| Alpha ratio, unvoiced, mean (dB) from embedding | -0.179 | -0.141 | -0.179 |
| Hammarberg index, unvoiced, mean from embedding | -0.240 | -0.195 | -0.240 |
| Slope 0–500 Hz, unvoiced, mean from embedding | 0.057 | -0.113 | 0.057 |
| Slope 500–1500 Hz, unvoiced, mean from embedding | -0.059 | -0.103 | -0.059 |
| Spectral flux, unvoiced, mean from embedding | -0.124 | -0.183 | -0.124 |
| Loudness peaks per second from embedding | 0.205 | -0.150 | 0.205 |
| Voiced segments per second from embedding | 0.106 | -0.178 | 0.106 |
| Voiced segment length, mean (s) from embedding | 0.151 | -0.004 | 0.151 |
| Voiced segment length, SD (s) from embedding | 0.006 | -0.047 | 0.006 |
| Unvoiced segment length, mean (s) from embedding | 0.180 | 0.015 | 0.180 |
| Unvoiced segment length, SD (s) from embedding | 0.099 | -0.077 | 0.099 |
| Equivalent sound level (dB) † from embedding | -0.098 | -0.028 | -0.098 |
| Embedding PC1 from pc10+raw | 0.487 | 0.348 | 0.487 |
| Embedding PC2 from pc10+raw | 0.148 | 0.051 | 0.148 |
| Embedding PC3 from pc10+raw | -0.013 | 0.024 | -0.013 |
| Embedding PC4 from pc10+raw | 0.096 | 0.066 | 0.096 |
| Embedding PC5 from pc10+raw | 0.296 | 0.215 | 0.296 |
| Embedding PC6 from pc10+raw | 0.376 | 0.367 | 0.376 |
| Embedding PC7 from pc10+raw | 0.039 | 0.053 | 0.039 |
| Embedding PC8 from pc10+raw | 0.148 | 0.136 | 0.148 |
| Embedding PC9 from pc10+raw | 0.116 | 0.122 | 0.116 |
| Embedding PC10 from pc10+raw | 0.044 | 0.056 | 0.044 |
| Embedding PC11 from pc10+raw | -0.007 | -0.107 | -0.007 |
| Embedding PC12 from pc10+raw | 0.033 | -0.010 | 0.033 |
| Embedding PC13 from pc10+raw | -0.033 | -0.012 | -0.033 |
| Embedding PC14 from pc10+raw | -0.025 | -0.075 | -0.025 |
| Embedding PC15 from pc10+raw | 0.010 | -0.009 | 0.010 |
| Embedding PC16 from pc10+raw | -0.034 | -0.070 | -0.034 |
| Embedding PC17 from pc10+raw | -0.104 | -0.071 | -0.104 |
| Embedding PC18 from pc10+raw | -0.030 | -0.055 | -0.030 |
| Embedding PC19 from pc10+raw | -0.025 | -0.099 | -0.025 |
| Embedding PC20 from pc10+raw | -0.103 | -0.120 | -0.103 |
