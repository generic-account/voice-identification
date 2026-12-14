# Speaker embeddings · offline analysis

Cells give original / regression residual / NAP. Leakage is pooled held-out R², identification is held-out cosine rank-1, and NAP rank is the full-data selection.

| Model | Noise floor | SNR | Bandwidth | Rate | NAP rank | ID rank-1 | kNN-10 overlap with pc10 | Top 3 CCA with pc10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ecapa | 0.127 / 0.134 / 0.049 | 0.205 / 0.130 / 0.055 | 0.189 / 0.116 / 0.084 | 0.025 / 0.531 / 0.014 | 6 | 1.000 / 0.999 / 0.999 | 0.031 / 0.025 / 0.021 | 0.788, 0.633, 0.547 / 0.763, 0.638, 0.472 / 0.674, 0.567, 0.459 |
| wavlm-base-plus-early | 0.882 / 0.329 / 0.348 | 0.897 / 0.313 / 0.343 | 0.541 / 0.384 / 0.244 | 0.055 / 0.507 / 0.015 | 8 | 0.988 / 0.986 / 0.997 | 0.092 / 0.076 / 0.060 | 0.924, 0.903, 0.869 / 0.906, 0.883, 0.824 / 0.895, 0.878, 0.807 |
| wavlm-base-plus-middle | 0.851 / 0.367 / 0.374 | 0.870 / 0.358 / 0.370 | 0.389 / 0.330 / 0.194 | 0.044 / 0.535 / 0.033 | 8 | 0.903 / 0.891 / 0.967 | 0.046 / 0.035 / 0.028 | 0.851, 0.773, 0.759 / 0.814, 0.704, 0.642 / 0.707, 0.663, 0.644 |
| wavlm-base-plus-late | 0.864 / 0.281 / 0.314 | 0.883 / 0.273 / 0.299 | 0.396 / 0.271 / 0.161 | 0.036 / 0.559 / 0.014 | 8 | 0.802 / 0.733 / 0.789 | 0.037 / 0.030 / 0.025 | 0.849, 0.753, 0.731 / 0.762, 0.624, 0.605 / 0.663, 0.648, 0.581 |
| wavlm-base-plus-sv | 0.288 / 0.095 / 0.125 | 0.311 / 0.091 / 0.148 | 0.108 / 0.167 / 0.053 | 0.007 / 0.514 / 0.002 | 8 | 0.972 / 0.928 / 0.964 | 0.024 / 0.023 / 0.021 | 0.785, 0.562, 0.501 / 0.765, 0.537, 0.447 / 0.670, 0.519, 0.388 |

857 catalog voices, 1714 readings, 857 paired voices. Readings per passage were grandfather 857, rainbow 857.

Source audio is CLAC (Haulcy & Glass, 2021), licensed CC BY-SA 4.0.

Recording descriptors are acoustic proxies. Speech dynamics can affect SNR, bandwidth, tilt and the reverberation proxy. Linear R² measures the signal recovered by these ridge probes. Negative R² indicates higher prediction error than the training-mean baseline.

The pooled analysis averages the available passages equally for each voice. The acoustic reference uses the benchmark’s Grandfather-first, Rainbow-fallback measurements. The raw leakage baseline includes all raw axes. The filtered raw block in pc10+raw excludes the benchmark’s absolute-loudness axes (†).

Each outer fold holds out voices for evaluation, with disjoint groups of remaining voices for fitting the cleaner and training ridge probes. Both passages of a speaker stay in the same group. R² sums squared errors and training-mean baseline errors across folds. Embedding PC targets are fitted inside the probe-training split and ordered by explained variance. Three-fold CV within the probe-training voices chooses the ridge penalty separately for each target by validation squared error. The grid runs from 10⁻⁸ to 10¹⁰ per training row in half-decade steps and includes the training-mean model (infinite penalty). Predictor scaling is refit in each inner fold. NAP rank is tuned by a separate three-way CV on the cleaner-training voices, minimizing mean positive quality-prediction R² with a 0.005 tolerance for smaller ranks.

CCA and neighbour overlap use the full-data representations. Neighbours use Euclidean distance on standardized embedding PCs and the existing PC coordinates. The combined acoustic space sums squared distances after median-distance scaling of each block.

## Recording conditions in the acoustic reference

| Descriptor | pc10 R² | Raw R² | Raw without absolute loudness R² |
| --- | --- | --- | --- |
| noise_floor_dbfs | 0.362 | 0.761 | 0.661 |
| snr_db | 0.372 | 0.765 | 0.676 |
| bandwidth_hz | 0.112 | 0.282 | 0.252 |
| noise_tilt_db_per_octave | 0.219 | 0.334 | 0.306 |
| clipping_fraction | 0.004 | 0.009 | 0.004 |
| dc_offset_fs | 0.000 | 0.000 | 0.000 |
| hum_50_db | -0.000 | 0.000 | -0.000 |
| hum_60_db | 0.055 | 0.127 | 0.128 |
| modulation_ratio_db | 0.278 | 0.452 | 0.430 |
| speech_level_dbfs | 0.000 | 0.852 | 0.764 |
| log2_original_rate_khz | 0.007 | 0.011 | 0.010 |

## ecapa

Speaker embedding head.

NAP removed 6 directions in the full-data fit. The five outer folds used 4, 4, 4, 2, 4 directions.

Speaker identification uses cosine and averages both directions. Held-out galleries contained 171–172 paired speakers. The full gallery is descriptive. Microphone and room may be shared across a speaker’s readings.


| Method | Held-out rank-1 | Held-out MRR | Full-gallery rank-1 | Full-gallery MRR |
| --- | --- | --- | --- | --- |
| original | 1.000 | 1.000 | 0.997 | 0.998 |
| residual | 0.999 | 1.000 | 0.996 | 0.997 |
| nap | 0.999 | 1.000 | 0.997 | 0.998 |

#### Channel leakage · pooled

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.127 | 0.134 | 0.049 |
| Quality from embedding · snr_db | 0.205 | 0.130 | 0.055 |
| Quality from embedding · bandwidth_hz | 0.189 | 0.116 | 0.084 |
| Quality from embedding · noise_tilt_db_per_octave | 0.022 | 0.111 | 0.021 |
| Quality from embedding · clipping_fraction | -0.002 | 0.211 | -0.003 |
| Quality from embedding · dc_offset_fs | -0.004 | -0.116 | -0.004 |
| Quality from embedding · hum_50_db | -0.008 | 0.105 | -0.006 |
| Quality from embedding · hum_60_db | -0.002 | 0.224 | 0.001 |
| Quality from embedding · modulation_ratio_db | 0.266 | 0.108 | 0.075 |
| Quality from embedding · speech_level_dbfs | 0.025 | 0.097 | 0.019 |
| Quality from embedding · log2_original_rate_khz | 0.025 | 0.531 | 0.014 |
| Embedding PC1 from quality | 0.060 | 0.274 | 0.003 |
| Embedding PC2 from quality | -0.000 | 0.018 | 0.006 |
| Embedding PC3 from quality | 0.005 | 0.037 | 0.003 |
| Embedding PC4 from quality | 0.006 | 0.045 | -0.033 |
| Embedding PC5 from quality | 0.010 | 0.039 | 0.004 |
| Embedding PC6 from quality | -0.001 | 0.054 | 0.002 |
| Embedding PC7 from quality | 0.001 | 0.029 | -0.011 |
| Embedding PC8 from quality | 0.003 | 0.022 | -0.008 |
| Embedding PC9 from quality | 0.003 | 0.117 | -0.001 |
| Embedding PC10 from quality | -0.003 | 0.016 | -0.000 |
| Embedding PC11 from quality | 0.010 | 0.013 | 0.000 |
| Embedding PC12 from quality | 0.005 | 0.013 | 0.004 |
| Embedding PC13 from quality | 0.003 | 0.017 | -0.008 |
| Embedding PC14 from quality | -0.006 | 0.016 | 0.000 |
| Embedding PC15 from quality | 0.004 | -0.003 | 0.002 |
| Embedding PC16 from quality | -0.004 | 0.021 | 0.002 |
| Embedding PC17 from quality | 0.004 | 0.001 | -0.000 |
| Embedding PC18 from quality | -0.003 | 0.003 | -0.002 |
| Embedding PC19 from quality | -0.001 | 0.012 | 0.002 |
| Embedding PC20 from quality | 0.010 | 0.024 | 0.005 |

#### Channel leakage · grandfather

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.135 | 0.130 | 0.049 |
| Quality from embedding · snr_db | 0.194 | 0.109 | 0.062 |
| Quality from embedding · bandwidth_hz | 0.212 | 0.115 | 0.087 |
| Quality from embedding · noise_tilt_db_per_octave | 0.016 | 0.106 | 0.016 |
| Quality from embedding · clipping_fraction | 0.003 | 0.504 | -0.003 |
| Quality from embedding · dc_offset_fs | -0.004 | -0.061 | -0.002 |
| Quality from embedding · hum_50_db | -0.008 | 0.161 | -0.007 |
| Quality from embedding · hum_60_db | 0.008 | 0.232 | 0.002 |
| Quality from embedding · modulation_ratio_db | 0.343 | 0.126 | 0.095 |
| Quality from embedding · speech_level_dbfs | 0.022 | 0.084 | 0.017 |
| Quality from embedding · log2_original_rate_khz | 0.019 | 0.518 | 0.012 |
| Embedding PC1 from quality | 0.029 | 0.316 | -0.005 |
| Embedding PC2 from quality | -0.008 | 0.021 | 0.009 |
| Embedding PC3 from quality | 0.004 | 0.067 | 0.012 |
| Embedding PC4 from quality | -0.005 | 0.103 | -0.001 |
| Embedding PC5 from quality | 0.007 | 0.022 | 0.012 |
| Embedding PC6 from quality | 0.010 | 0.185 | 0.006 |
| Embedding PC7 from quality | 0.003 | 0.055 | -0.008 |
| Embedding PC8 from quality | -0.003 | 0.021 | -0.006 |
| Embedding PC9 from quality | 0.006 | 0.139 | -0.004 |
| Embedding PC10 from quality | 0.018 | 0.050 | 0.001 |
| Embedding PC11 from quality | 0.012 | 0.039 | -0.001 |
| Embedding PC12 from quality | 0.001 | 0.015 | 0.003 |
| Embedding PC13 from quality | 0.017 | 0.056 | 0.005 |
| Embedding PC14 from quality | -0.005 | 0.016 | -0.002 |
| Embedding PC15 from quality | -0.000 | 0.016 | -0.000 |
| Embedding PC16 from quality | 0.003 | 0.009 | 0.003 |
| Embedding PC17 from quality | 0.003 | 0.001 | -0.005 |
| Embedding PC18 from quality | 0.001 | 0.008 | -0.007 |
| Embedding PC19 from quality | -0.000 | 0.020 | 0.001 |
| Embedding PC20 from quality | -0.008 | 0.022 | 0.004 |

#### Channel leakage · rainbow

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.103 | 0.141 | 0.042 |
| Quality from embedding · snr_db | 0.120 | 0.159 | 0.046 |
| Quality from embedding · bandwidth_hz | 0.158 | 0.114 | 0.069 |
| Quality from embedding · noise_tilt_db_per_octave | 0.013 | 0.188 | 0.010 |
| Quality from embedding · clipping_fraction | -0.000 | -0.164 | -0.000 |
| Quality from embedding · dc_offset_fs | -0.004 | -0.057 | -0.004 |
| Quality from embedding · hum_50_db | 0.009 | 0.275 | 0.009 |
| Quality from embedding · hum_60_db | -0.000 | 0.263 | 0.001 |
| Quality from embedding · modulation_ratio_db | 0.151 | 0.246 | 0.040 |
| Quality from embedding · speech_level_dbfs | 0.024 | 0.101 | 0.012 |
| Quality from embedding · log2_original_rate_khz | 0.027 | 0.514 | 0.016 |
| Embedding PC1 from quality | 0.050 | 0.257 | 0.004 |
| Embedding PC2 from quality | 0.001 | 0.030 | -0.001 |
| Embedding PC3 from quality | -0.001 | -0.003 | 0.005 |
| Embedding PC4 from quality | 0.003 | 0.075 | -0.057 |
| Embedding PC5 from quality | -0.002 | 0.027 | 0.003 |
| Embedding PC6 from quality | 0.001 | 0.091 | -0.006 |
| Embedding PC7 from quality | 0.004 | 0.019 | 0.004 |
| Embedding PC8 from quality | -0.000 | 0.038 | 0.002 |
| Embedding PC9 from quality | 0.007 | 0.035 | -0.022 |
| Embedding PC10 from quality | -0.003 | 0.001 | -0.005 |
| Embedding PC11 from quality | 0.001 | 0.019 | -0.001 |
| Embedding PC12 from quality | -0.004 | 0.018 | 0.002 |
| Embedding PC13 from quality | 0.001 | 0.015 | 0.004 |
| Embedding PC14 from quality | -0.002 | -0.112 | 0.001 |
| Embedding PC15 from quality | -0.005 | 0.028 | 0.001 |
| Embedding PC16 from quality | 0.003 | 0.025 | 0.001 |
| Embedding PC17 from quality | -0.000 | 0.011 | -0.000 |
| Embedding PC18 from quality | 0.000 | 0.012 | 0.002 |
| Embedding PC19 from quality | -0.003 | 0.019 | 0.000 |
| Embedding PC20 from quality | -0.001 | 0.011 | -0.004 |


| Method | kNN-10 overlap with pc10 | kNN-10 overlap with pc10+raw | CCA canonical correlations with pc10 |
| --- | --- | --- | --- |
| original | 0.031 | 0.031 | 0.788, 0.633, 0.547, 0.459, 0.438, 0.352, 0.322, 0.272, 0.241, 0.147 |
| residual | 0.025 | 0.028 | 0.763, 0.638, 0.472, 0.400, 0.368, 0.340, 0.325, 0.218, 0.177, 0.125 |
| nap | 0.021 | 0.025 | 0.674, 0.567, 0.459, 0.373, 0.346, 0.310, 0.253, 0.205, 0.175, 0.113 |


| Acoustic comparison · held-out R² | original | residual | nap |
| --- | --- | --- | --- |
| Explorer PC1 from embedding | 0.437 | 0.370 | 0.391 |
| Explorer PC2 from embedding | 0.492 | 0.500 | 0.418 |
| Explorer PC3 from embedding | 0.294 | 0.275 | 0.280 |
| Explorer PC4 from embedding | 0.249 | 0.124 | 0.126 |
| Explorer PC5 from embedding | 0.279 | 0.229 | 0.251 |
| Explorer PC6 from embedding | 0.380 | 0.349 | 0.346 |
| Explorer PC7 from embedding | 0.324 | 0.259 | 0.299 |
| Explorer PC8 from embedding | 0.309 | 0.208 | 0.238 |
| Explorer PC9 from embedding | 0.326 | 0.194 | 0.230 |
| Explorer PC10 from embedding | 0.011 | 0.011 | 0.010 |
| Pitch, mean (Hz) from embedding | 0.549 | 0.480 | 0.509 |
| Pitch, variation from embedding | 0.393 | 0.340 | 0.337 |
| Pitch, 20th percentile (Hz) from embedding | 0.661 | 0.616 | 0.605 |
| Pitch, median (Hz) from embedding | 0.683 | 0.646 | 0.633 |
| Pitch, 80th percentile (Hz) from embedding | 0.412 | 0.376 | 0.394 |
| Pitch, 20–80 range (st) from embedding | 0.218 | 0.203 | 0.206 |
| Pitch, rising slope (st) from embedding | 0.073 | 0.059 | 0.071 |
| Pitch, rising slope variation (st) from embedding | 0.037 | 0.030 | 0.036 |
| Pitch, falling slope (st) from embedding | 0.052 | 0.030 | 0.039 |
| Pitch, falling slope variation (st) from embedding | 0.005 | 0.001 | 0.009 |
| Loudness, mean † from embedding | 0.334 | 0.263 | 0.307 |
| Loudness, variation from embedding | 0.240 | 0.136 | 0.148 |
| Loudness, 20th percentile † from embedding | 0.119 | 0.090 | 0.073 |
| Loudness, median † from embedding | 0.286 | 0.206 | 0.275 |
| Loudness, 80th percentile † from embedding | 0.372 | 0.290 | 0.325 |
| Loudness, 20–80 range † from embedding | 0.381 | 0.290 | 0.312 |
| Loudness, rising slope † from embedding | 0.309 | 0.294 | 0.294 |
| Loudness, rising slope variation † from embedding | 0.203 | 0.216 | 0.183 |
| Loudness, falling slope † from embedding | 0.276 | 0.255 | 0.243 |
| Loudness, falling slope variation † from embedding | 0.156 | 0.170 | 0.143 |
| Spectral flux, mean from embedding | 0.230 | 0.171 | 0.217 |
| Spectral flux, variation from embedding | 0.172 | 0.127 | 0.140 |
| MFCC 1, mean from embedding | 0.425 | 0.328 | 0.382 |
| MFCC 1, variation from embedding | 0.236 | 0.155 | 0.212 |
| MFCC 2, mean from embedding | 0.353 | 0.323 | 0.351 |
| MFCC 2, variation from embedding | -0.003 | -0.002 | -0.002 |
| MFCC 3, mean from embedding | 0.266 | 0.240 | 0.261 |
| MFCC 3, variation from embedding | 0.007 | 0.000 | 0.005 |
| MFCC 4, mean from embedding | 0.311 | 0.289 | 0.294 |
| MFCC 4, variation from embedding | -0.000 | -0.001 | 0.000 |
| Jitter, mean from embedding | 0.223 | 0.190 | 0.180 |
| Jitter, variation from embedding | 0.040 | 0.039 | 0.036 |
| Shimmer, mean (dB) from embedding | 0.358 | 0.301 | 0.296 |
| Shimmer, variation from embedding | 0.351 | 0.287 | 0.312 |
| Harmonics-to-noise, mean (dB) from embedding | 0.574 | 0.538 | 0.520 |
| Harmonics-to-noise, variation from embedding | 0.333 | 0.251 | 0.270 |
| H1–H2, mean (dB) from embedding | 0.430 | 0.402 | 0.405 |
| H1–H2, variation from embedding | 0.046 | 0.044 | 0.037 |
| H1–A3, mean (dB) from embedding | 0.591 | 0.522 | 0.547 |
| H1–A3, variation from embedding | 0.363 | 0.296 | 0.314 |
| F1, mean (Hz) from embedding | 0.185 | 0.181 | 0.178 |
| F1, variation from embedding | 0.324 | 0.311 | 0.312 |
| F1 bandwidth, mean (Hz) from embedding | 0.236 | 0.207 | 0.227 |
| F1 bandwidth, variation from embedding | 0.292 | 0.226 | 0.271 |
| F1 level re F0, mean (dB) from embedding | 0.331 | 0.205 | 0.286 |
| F1 level re F0, variation from embedding | 0.360 | 0.239 | 0.310 |
| F2, mean (Hz) from embedding | 0.213 | 0.199 | 0.203 |
| F2, variation from embedding | 0.248 | 0.226 | 0.227 |
| F2 bandwidth, mean (Hz) from embedding | 0.206 | 0.187 | 0.199 |
| F2 bandwidth, variation from embedding | 0.263 | 0.259 | 0.261 |
| F2 level re F0, mean (dB) from embedding | 0.380 | 0.257 | 0.328 |
| F2 level re F0, variation from embedding | 0.445 | 0.302 | 0.376 |
| F3, mean (Hz) from embedding | 0.340 | 0.340 | 0.328 |
| F3, variation from embedding | 0.357 | 0.305 | 0.328 |
| F3 bandwidth, mean (Hz) from embedding | 0.161 | 0.131 | 0.142 |
| F3 bandwidth, variation from embedding | 0.316 | 0.280 | 0.288 |
| F3 level re F0, mean (dB) from embedding | 0.383 | 0.260 | 0.330 |
| F3 level re F0, variation from embedding | 0.472 | 0.332 | 0.418 |
| Alpha ratio, voiced, mean (dB) from embedding | 0.521 | 0.449 | 0.490 |
| Alpha ratio, voiced, variation from embedding | 0.248 | 0.195 | 0.222 |
| Hammarberg index, voiced, mean from embedding | 0.560 | 0.507 | 0.530 |
| Hammarberg index, voiced, variation from embedding | 0.325 | 0.237 | 0.268 |
| Slope 0–500 Hz, voiced, mean from embedding | 0.238 | 0.242 | 0.196 |
| Slope 0–500 Hz, voiced, variation from embedding | 0.180 | 0.179 | 0.152 |
| Slope 500–1500 Hz, voiced, mean from embedding | 0.264 | 0.251 | 0.255 |
| Slope 500–1500 Hz, voiced, variation from embedding | 0.157 | 0.113 | 0.138 |
| Spectral flux, voiced, mean from embedding | 0.237 | 0.218 | 0.227 |
| Spectral flux, voiced, variation from embedding | 0.060 | 0.053 | 0.059 |
| MFCC 1, voiced, mean from embedding | 0.545 | 0.444 | 0.497 |
| MFCC 1, voiced, variation from embedding | 0.320 | 0.216 | 0.254 |
| MFCC 2, voiced, mean from embedding | 0.531 | 0.491 | 0.519 |
| MFCC 2, voiced, variation from embedding | -0.002 | -0.001 | -0.001 |
| MFCC 3, voiced, mean from embedding | 0.405 | 0.353 | 0.396 |
| MFCC 3, voiced, variation from embedding | 0.002 | -0.001 | 0.003 |
| MFCC 4, voiced, mean from embedding | 0.421 | 0.406 | 0.414 |
| MFCC 4, voiced, variation from embedding | 0.010 | 0.009 | 0.008 |
| Alpha ratio, unvoiced, mean (dB) from embedding | 0.164 | 0.136 | 0.151 |
| Hammarberg index, unvoiced, mean from embedding | 0.159 | 0.125 | 0.148 |
| Slope 0–500 Hz, unvoiced, mean from embedding | 0.168 | 0.104 | 0.094 |
| Slope 500–1500 Hz, unvoiced, mean from embedding | 0.125 | 0.110 | 0.084 |
| Spectral flux, unvoiced, mean from embedding | 0.170 | 0.149 | 0.098 |
| Loudness peaks per second from embedding | 0.322 | 0.107 | 0.124 |
| Voiced segments per second from embedding | 0.215 | 0.055 | 0.067 |
| Voiced segment length, mean (s) from embedding | 0.441 | 0.257 | 0.256 |
| Voiced segment length, SD (s) from embedding | 0.287 | 0.139 | 0.171 |
| Unvoiced segment length, mean (s) from embedding | 0.186 | 0.064 | 0.121 |
| Unvoiced segment length, SD (s) from embedding | 0.091 | 0.049 | 0.066 |
| Equivalent sound level (dB) † from embedding | 0.140 | 0.100 | 0.117 |
| Embedding PC1 from pc10+raw | 0.593 | 0.294 | 0.287 |
| Embedding PC2 from pc10+raw | 0.169 | 0.195 | 0.260 |
| Embedding PC3 from pc10+raw | 0.169 | 0.189 | 0.135 |
| Embedding PC4 from pc10+raw | 0.190 | 0.150 | 0.184 |
| Embedding PC5 from pc10+raw | 0.197 | 0.142 | 0.219 |
| Embedding PC6 from pc10+raw | 0.185 | 0.136 | 0.161 |
| Embedding PC7 from pc10+raw | 0.112 | 0.139 | 0.196 |
| Embedding PC8 from pc10+raw | 0.137 | 0.169 | 0.076 |
| Embedding PC9 from pc10+raw | 0.107 | 0.111 | 0.159 |
| Embedding PC10 from pc10+raw | 0.123 | 0.134 | 0.094 |
| Embedding PC11 from pc10+raw | 0.154 | 0.086 | 0.064 |
| Embedding PC12 from pc10+raw | 0.072 | 0.131 | 0.067 |
| Embedding PC13 from pc10+raw | 0.075 | 0.036 | 0.063 |
| Embedding PC14 from pc10+raw | 0.038 | 0.021 | 0.077 |
| Embedding PC15 from pc10+raw | 0.027 | 0.022 | 0.018 |
| Embedding PC16 from pc10+raw | 0.058 | 0.038 | 0.054 |
| Embedding PC17 from pc10+raw | 0.031 | 0.018 | 0.015 |
| Embedding PC18 from pc10+raw | 0.053 | 0.030 | 0.071 |
| Embedding PC19 from pc10+raw | 0.054 | 0.055 | 0.070 |
| Embedding PC20 from pc10+raw | 0.078 | 0.016 | 0.041 |

## wavlm-base-plus-early

Mean of mean/std-pooled hidden layers 0–4.

NAP removed 8 directions in the full-data fit. The five outer folds used 11, 8, 8, 11, 8 directions.

Speaker identification uses cosine and averages both directions. Held-out galleries contained 171–172 paired speakers. The full gallery is descriptive. Microphone and room may be shared across a speaker’s readings.


| Method | Held-out rank-1 | Held-out MRR | Full-gallery rank-1 | Full-gallery MRR |
| --- | --- | --- | --- | --- |
| original | 0.988 | 0.991 | 0.980 | 0.985 |
| residual | 0.986 | 0.991 | 0.974 | 0.981 |
| nap | 0.997 | 0.998 | 0.993 | 0.995 |

#### Channel leakage · pooled

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.882 | 0.329 | 0.348 |
| Quality from embedding · snr_db | 0.897 | 0.313 | 0.343 |
| Quality from embedding · bandwidth_hz | 0.541 | 0.384 | 0.244 |
| Quality from embedding · noise_tilt_db_per_octave | 0.532 | 0.313 | 0.195 |
| Quality from embedding · clipping_fraction | 0.004 | 0.198 | -0.003 |
| Quality from embedding · dc_offset_fs | 0.000 | 0.132 | 0.000 |
| Quality from embedding · hum_50_db | 0.006 | 0.348 | -0.007 |
| Quality from embedding · hum_60_db | 0.277 | 0.453 | 0.144 |
| Quality from embedding · modulation_ratio_db | 0.562 | 0.313 | 0.197 |
| Quality from embedding · speech_level_dbfs | 0.557 | 0.369 | 0.166 |
| Quality from embedding · log2_original_rate_khz | 0.055 | 0.507 | 0.015 |
| Embedding PC1 from quality | 0.668 | 0.132 | 0.007 |
| Embedding PC2 from quality | 0.371 | 0.179 | 0.010 |
| Embedding PC3 from quality | 0.113 | -0.004 | 0.007 |
| Embedding PC4 from quality | 0.006 | 0.088 | 0.008 |
| Embedding PC5 from quality | 0.033 | 0.219 | -0.010 |
| Embedding PC6 from quality | 0.068 | 0.026 | 0.003 |
| Embedding PC7 from quality | 0.075 | 0.021 | -0.001 |
| Embedding PC8 from quality | -0.009 | -0.004 | 0.004 |
| Embedding PC9 from quality | -0.082 | 0.022 | 0.015 |
| Embedding PC10 from quality | 0.023 | 0.010 | -0.001 |
| Embedding PC11 from quality | 0.055 | 0.036 | -0.015 |
| Embedding PC12 from quality | 0.022 | -0.087 | 0.018 |
| Embedding PC13 from quality | 0.033 | 0.028 | -0.007 |
| Embedding PC14 from quality | 0.014 | 0.212 | 0.005 |
| Embedding PC15 from quality | 0.045 | 0.014 | 0.004 |
| Embedding PC16 from quality | 0.033 | 0.009 | 0.014 |
| Embedding PC17 from quality | 0.017 | 0.025 | 0.016 |
| Embedding PC18 from quality | 0.010 | 0.008 | 0.023 |
| Embedding PC19 from quality | 0.095 | 0.005 | 0.004 |
| Embedding PC20 from quality | 0.053 | 0.007 | -0.001 |

#### Channel leakage · grandfather

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.854 | 0.501 | 0.420 |
| Quality from embedding · snr_db | 0.869 | 0.491 | 0.441 |
| Quality from embedding · bandwidth_hz | 0.537 | 0.429 | 0.261 |
| Quality from embedding · noise_tilt_db_per_octave | 0.451 | 0.336 | 0.182 |
| Quality from embedding · clipping_fraction | 0.004 | 0.522 | 0.003 |
| Quality from embedding · dc_offset_fs | 0.000 | 0.110 | 0.000 |
| Quality from embedding · hum_50_db | 0.007 | 0.427 | -0.001 |
| Quality from embedding · hum_60_db | 0.283 | 0.556 | 0.163 |
| Quality from embedding · modulation_ratio_db | 0.603 | 0.499 | 0.348 |
| Quality from embedding · speech_level_dbfs | 0.509 | 0.397 | 0.149 |
| Quality from embedding · log2_original_rate_khz | 0.054 | 0.510 | 0.015 |
| Embedding PC1 from quality | 0.612 | 0.137 | 0.007 |
| Embedding PC2 from quality | 0.402 | 0.376 | 0.009 |
| Embedding PC3 from quality | 0.142 | 0.001 | 0.006 |
| Embedding PC4 from quality | 0.006 | 0.098 | 0.006 |
| Embedding PC5 from quality | 0.071 | 0.262 | -0.005 |
| Embedding PC6 from quality | 0.047 | 0.039 | -0.003 |
| Embedding PC7 from quality | 0.052 | 0.074 | 0.011 |
| Embedding PC8 from quality | 0.028 | 0.033 | 0.019 |
| Embedding PC9 from quality | -0.007 | 0.034 | -0.008 |
| Embedding PC10 from quality | 0.036 | 0.008 | -0.001 |
| Embedding PC11 from quality | 0.053 | 0.020 | 0.005 |
| Embedding PC12 from quality | 0.040 | 0.026 | 0.010 |
| Embedding PC13 from quality | 0.014 | 0.047 | 0.028 |
| Embedding PC14 from quality | 0.048 | 0.138 | 0.008 |
| Embedding PC15 from quality | 0.024 | 0.021 | 0.006 |
| Embedding PC16 from quality | 0.047 | 0.049 | -0.000 |
| Embedding PC17 from quality | 0.036 | 0.019 | 0.028 |
| Embedding PC18 from quality | 0.050 | 0.025 | 0.024 |
| Embedding PC19 from quality | 0.042 | 0.011 | 0.005 |
| Embedding PC20 from quality | 0.055 | 0.021 | 0.024 |

#### Channel leakage · rainbow

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.830 | 0.330 | 0.298 |
| Quality from embedding · snr_db | 0.843 | 0.334 | 0.294 |
| Quality from embedding · bandwidth_hz | 0.487 | 0.348 | 0.183 |
| Quality from embedding · noise_tilt_db_per_octave | 0.452 | 0.388 | 0.128 |
| Quality from embedding · clipping_fraction | 0.001 | -0.013 | -0.004 |
| Quality from embedding · dc_offset_fs | 0.000 | 0.066 | 0.000 |
| Quality from embedding · hum_50_db | -0.001 | 0.505 | -0.000 |
| Quality from embedding · hum_60_db | 0.164 | 0.408 | 0.056 |
| Quality from embedding · modulation_ratio_db | 0.429 | 0.520 | 0.180 |
| Quality from embedding · speech_level_dbfs | 0.516 | 0.322 | 0.157 |
| Quality from embedding · log2_original_rate_khz | 0.049 | 0.536 | 0.014 |
| Embedding PC1 from quality | 0.562 | 0.060 | 0.003 |
| Embedding PC2 from quality | 0.330 | 0.212 | 0.003 |
| Embedding PC3 from quality | 0.028 | 0.002 | 0.004 |
| Embedding PC4 from quality | 0.017 | 0.236 | 0.010 |
| Embedding PC5 from quality | 0.021 | 0.018 | -0.006 |
| Embedding PC6 from quality | 0.061 | 0.031 | 0.006 |
| Embedding PC7 from quality | 0.073 | 0.022 | 0.001 |
| Embedding PC8 from quality | -0.066 | 0.026 | -0.017 |
| Embedding PC9 from quality | 0.013 | 0.048 | -0.004 |
| Embedding PC10 from quality | 0.015 | 0.005 | -0.003 |
| Embedding PC11 from quality | 0.022 | 0.014 | 0.006 |
| Embedding PC12 from quality | 0.001 | 0.028 | 0.003 |
| Embedding PC13 from quality | 0.042 | 0.033 | -0.009 |
| Embedding PC14 from quality | 0.014 | 0.013 | -0.017 |
| Embedding PC15 from quality | 0.038 | 0.029 | -0.000 |
| Embedding PC16 from quality | 0.018 | 0.003 | 0.002 |
| Embedding PC17 from quality | 0.003 | 0.035 | 0.008 |
| Embedding PC18 from quality | 0.018 | 0.018 | 0.008 |
| Embedding PC19 from quality | 0.035 | 0.003 | -0.006 |
| Embedding PC20 from quality | 0.015 | -0.003 | -0.011 |


| Method | kNN-10 overlap with pc10 | kNN-10 overlap with pc10+raw | CCA canonical correlations with pc10 |
| --- | --- | --- | --- |
| original | 0.092 | 0.114 | 0.924, 0.903, 0.869, 0.838, 0.814, 0.789, 0.724, 0.664, 0.633, 0.246 |
| residual | 0.076 | 0.091 | 0.906, 0.883, 0.824, 0.784, 0.745, 0.653, 0.604, 0.595, 0.495, 0.231 |
| nap | 0.060 | 0.079 | 0.895, 0.878, 0.807, 0.744, 0.676, 0.565, 0.544, 0.439, 0.344, 0.214 |


| Acoustic comparison · held-out R² | original | residual | nap |
| --- | --- | --- | --- |
| Explorer PC1 from embedding | 0.752 | 0.692 | 0.686 |
| Explorer PC2 from embedding | 0.815 | 0.780 | 0.774 |
| Explorer PC3 from embedding | 0.747 | 0.708 | 0.707 |
| Explorer PC4 from embedding | 0.733 | 0.542 | 0.534 |
| Explorer PC5 from embedding | 0.710 | 0.603 | 0.626 |
| Explorer PC6 from embedding | 0.837 | 0.761 | 0.757 |
| Explorer PC7 from embedding | 0.742 | 0.596 | 0.611 |
| Explorer PC8 from embedding | 0.640 | 0.565 | 0.568 |
| Explorer PC9 from embedding | 0.575 | 0.463 | 0.465 |
| Explorer PC10 from embedding | 0.090 | 0.068 | 0.079 |
| Pitch, mean (Hz) from embedding | 0.787 | 0.746 | 0.766 |
| Pitch, variation from embedding | 0.657 | 0.602 | 0.595 |
| Pitch, 20th percentile (Hz) from embedding | 0.778 | 0.747 | 0.746 |
| Pitch, median (Hz) from embedding | 0.876 | 0.840 | 0.845 |
| Pitch, 80th percentile (Hz) from embedding | 0.724 | 0.693 | 0.700 |
| Pitch, 20–80 range (st) from embedding | 0.602 | 0.577 | 0.583 |
| Pitch, rising slope (st) from embedding | 0.213 | 0.189 | 0.179 |
| Pitch, rising slope variation (st) from embedding | 0.089 | 0.074 | 0.077 |
| Pitch, falling slope (st) from embedding | 0.240 | 0.208 | 0.212 |
| Pitch, falling slope variation (st) from embedding | 0.066 | 0.044 | 0.067 |
| Loudness, mean † from embedding | 0.704 | 0.459 | 0.460 |
| Loudness, variation from embedding | 0.803 | 0.558 | 0.551 |
| Loudness, 20th percentile † from embedding | 0.765 | 0.373 | 0.397 |
| Loudness, median † from embedding | 0.710 | 0.463 | 0.473 |
| Loudness, 80th percentile † from embedding | 0.708 | 0.483 | 0.473 |
| Loudness, 20–80 range † from embedding | 0.714 | 0.486 | 0.458 |
| Loudness, rising slope † from embedding | 0.626 | 0.465 | 0.437 |
| Loudness, rising slope variation † from embedding | 0.494 | 0.393 | 0.365 |
| Loudness, falling slope † from embedding | 0.667 | 0.494 | 0.458 |
| Loudness, falling slope variation † from embedding | 0.552 | 0.408 | 0.386 |
| Spectral flux, mean from embedding | 0.611 | 0.398 | 0.360 |
| Spectral flux, variation from embedding | 0.723 | 0.586 | 0.585 |
| MFCC 1, mean from embedding | 0.737 | 0.587 | 0.606 |
| MFCC 1, variation from embedding | 0.488 | 0.347 | 0.336 |
| MFCC 2, mean from embedding | 0.831 | 0.706 | 0.752 |
| MFCC 2, variation from embedding | 0.005 | 0.001 | 0.009 |
| MFCC 3, mean from embedding | 0.810 | 0.771 | 0.787 |
| MFCC 3, variation from embedding | 0.024 | 0.014 | 0.013 |
| MFCC 4, mean from embedding | 0.854 | 0.821 | 0.832 |
| MFCC 4, variation from embedding | 0.001 | -0.004 | -0.001 |
| Jitter, mean from embedding | 0.469 | 0.419 | 0.446 |
| Jitter, variation from embedding | 0.074 | 0.055 | 0.091 |
| Shimmer, mean (dB) from embedding | 0.701 | 0.585 | 0.631 |
| Shimmer, variation from embedding | 0.764 | 0.674 | 0.706 |
| Harmonics-to-noise, mean (dB) from embedding | 0.801 | 0.754 | 0.766 |
| Harmonics-to-noise, variation from embedding | 0.606 | 0.529 | 0.544 |
| H1–H2, mean (dB) from embedding | 0.632 | 0.605 | 0.608 |
| H1–H2, variation from embedding | 0.109 | 0.117 | 0.118 |
| H1–A3, mean (dB) from embedding | 0.778 | 0.722 | 0.729 |
| H1–A3, variation from embedding | 0.633 | 0.538 | 0.567 |
| F1, mean (Hz) from embedding | 0.614 | 0.585 | 0.592 |
| F1, variation from embedding | 0.657 | 0.633 | 0.633 |
| F1 bandwidth, mean (Hz) from embedding | 0.597 | 0.562 | 0.560 |
| F1 bandwidth, variation from embedding | 0.651 | 0.591 | 0.590 |
| F1 level re F0, mean (dB) from embedding | 0.736 | 0.626 | 0.629 |
| F1 level re F0, variation from embedding | 0.740 | 0.636 | 0.637 |
| F2, mean (Hz) from embedding | 0.584 | 0.582 | 0.574 |
| F2, variation from embedding | 0.572 | 0.518 | 0.537 |
| F2 bandwidth, mean (Hz) from embedding | 0.495 | 0.460 | 0.473 |
| F2 bandwidth, variation from embedding | 0.569 | 0.543 | 0.533 |
| F2 level re F0, mean (dB) from embedding | 0.772 | 0.643 | 0.638 |
| F2 level re F0, variation from embedding | 0.794 | 0.667 | 0.670 |
| F3, mean (Hz) from embedding | 0.612 | 0.615 | 0.605 |
| F3, variation from embedding | 0.580 | 0.539 | 0.561 |
| F3 bandwidth, mean (Hz) from embedding | 0.431 | 0.410 | 0.417 |
| F3 bandwidth, variation from embedding | 0.541 | 0.518 | 0.515 |
| F3 level re F0, mean (dB) from embedding | 0.764 | 0.641 | 0.635 |
| F3 level re F0, variation from embedding | 0.784 | 0.677 | 0.674 |
| Alpha ratio, voiced, mean (dB) from embedding | 0.777 | 0.724 | 0.757 |
| Alpha ratio, voiced, variation from embedding | 0.487 | 0.433 | 0.420 |
| Hammarberg index, voiced, mean from embedding | 0.776 | 0.748 | 0.745 |
| Hammarberg index, voiced, variation from embedding | 0.698 | 0.635 | 0.626 |
| Slope 0–500 Hz, voiced, mean from embedding | 0.853 | 0.720 | 0.734 |
| Slope 0–500 Hz, voiced, variation from embedding | 0.684 | 0.579 | 0.591 |
| Slope 500–1500 Hz, voiced, mean from embedding | 0.828 | 0.775 | 0.789 |
| Slope 500–1500 Hz, voiced, variation from embedding | 0.512 | 0.444 | 0.476 |
| Spectral flux, voiced, mean from embedding | 0.565 | 0.409 | 0.355 |
| Spectral flux, voiced, variation from embedding | 0.542 | 0.515 | 0.523 |
| MFCC 1, voiced, mean from embedding | 0.768 | 0.672 | 0.675 |
| MFCC 1, voiced, variation from embedding | 0.633 | 0.511 | 0.502 |
| MFCC 2, voiced, mean from embedding | 0.831 | 0.694 | 0.785 |
| MFCC 2, voiced, variation from embedding | -0.004 | -0.005 | -0.003 |
| MFCC 3, voiced, mean from embedding | 0.803 | 0.769 | 0.783 |
| MFCC 3, voiced, variation from embedding | 0.007 | -0.005 | 0.009 |
| MFCC 4, voiced, mean from embedding | 0.839 | 0.813 | 0.820 |
| MFCC 4, voiced, variation from embedding | 0.033 | 0.031 | 0.039 |
| Alpha ratio, unvoiced, mean (dB) from embedding | 0.694 | 0.637 | 0.627 |
| Hammarberg index, unvoiced, mean from embedding | 0.658 | 0.585 | 0.585 |
| Slope 0–500 Hz, unvoiced, mean from embedding | 0.843 | 0.550 | 0.598 |
| Slope 500–1500 Hz, unvoiced, mean from embedding | 0.801 | 0.606 | 0.600 |
| Spectral flux, unvoiced, mean from embedding | 0.583 | 0.441 | 0.400 |
| Loudness peaks per second from embedding | 0.716 | 0.363 | 0.411 |
| Voiced segments per second from embedding | 0.631 | 0.396 | 0.398 |
| Voiced segment length, mean (s) from embedding | 0.726 | 0.567 | 0.568 |
| Voiced segment length, SD (s) from embedding | 0.581 | 0.433 | 0.423 |
| Unvoiced segment length, mean (s) from embedding | 0.689 | 0.501 | 0.500 |
| Unvoiced segment length, SD (s) from embedding | 0.595 | 0.396 | 0.397 |
| Equivalent sound level (dB) † from embedding | 0.517 | 0.310 | 0.243 |
| Embedding PC1 from pc10+raw | 0.703 | 0.381 | 0.655 |
| Embedding PC2 from pc10+raw | 0.699 | 0.205 | 0.485 |
| Embedding PC3 from pc10+raw | 0.550 | 0.675 | 0.645 |
| Embedding PC4 from pc10+raw | 0.814 | 0.414 | 0.558 |
| Embedding PC5 from pc10+raw | 0.546 | 0.505 | 0.499 |
| Embedding PC6 from pc10+raw | 0.667 | 0.433 | 0.477 |
| Embedding PC7 from pc10+raw | 0.570 | 0.359 | 0.508 |
| Embedding PC8 from pc10+raw | 0.432 | 0.351 | 0.528 |
| Embedding PC9 from pc10+raw | 0.555 | 0.448 | 0.520 |
| Embedding PC10 from pc10+raw | 0.564 | 0.279 | 0.501 |
| Embedding PC11 from pc10+raw | 0.487 | 0.396 | 0.401 |
| Embedding PC12 from pc10+raw | 0.472 | 0.494 | 0.364 |
| Embedding PC13 from pc10+raw | 0.593 | 0.371 | 0.378 |
| Embedding PC14 from pc10+raw | 0.492 | 0.321 | 0.326 |
| Embedding PC15 from pc10+raw | 0.517 | 0.352 | 0.176 |
| Embedding PC16 from pc10+raw | 0.346 | 0.278 | 0.346 |
| Embedding PC17 from pc10+raw | 0.318 | 0.325 | 0.269 |
| Embedding PC18 from pc10+raw | 0.318 | 0.184 | 0.322 |
| Embedding PC19 from pc10+raw | 0.237 | 0.181 | 0.211 |
| Embedding PC20 from pc10+raw | 0.319 | 0.282 | 0.224 |

## wavlm-base-plus-middle

Mean of mean/std-pooled hidden layers 5–8.

NAP removed 8 directions in the full-data fit. The five outer folds used 4, 6, 6, 2, 4 directions.

Speaker identification uses cosine and averages both directions. Held-out galleries contained 171–172 paired speakers. The full gallery is descriptive. Microphone and room may be shared across a speaker’s readings.


| Method | Held-out rank-1 | Held-out MRR | Full-gallery rank-1 | Full-gallery MRR |
| --- | --- | --- | --- | --- |
| original | 0.903 | 0.928 | 0.856 | 0.886 |
| residual | 0.891 | 0.920 | 0.813 | 0.857 |
| nap | 0.967 | 0.980 | 0.912 | 0.939 |

#### Channel leakage · pooled

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.851 | 0.367 | 0.374 |
| Quality from embedding · snr_db | 0.870 | 0.358 | 0.370 |
| Quality from embedding · bandwidth_hz | 0.389 | 0.330 | 0.194 |
| Quality from embedding · noise_tilt_db_per_octave | 0.270 | 0.382 | 0.129 |
| Quality from embedding · clipping_fraction | 0.004 | 0.252 | 0.001 |
| Quality from embedding · dc_offset_fs | 0.000 | 0.159 | 0.000 |
| Quality from embedding · hum_50_db | -0.001 | 0.326 | -0.006 |
| Quality from embedding · hum_60_db | 0.163 | 0.486 | 0.103 |
| Quality from embedding · modulation_ratio_db | 0.533 | 0.262 | 0.147 |
| Quality from embedding · speech_level_dbfs | 0.241 | 0.311 | 0.172 |
| Quality from embedding · log2_original_rate_khz | 0.044 | 0.535 | 0.033 |
| Embedding PC1 from quality | 0.421 | 0.005 | 0.001 |
| Embedding PC2 from quality | 0.381 | 0.096 | 0.037 |
| Embedding PC3 from quality | 0.202 | 0.323 | 0.024 |
| Embedding PC4 from quality | -0.045 | 0.122 | 0.015 |
| Embedding PC5 from quality | 0.083 | 0.016 | 0.015 |
| Embedding PC6 from quality | 0.061 | 0.007 | -0.001 |
| Embedding PC7 from quality | 0.090 | 0.014 | -0.032 |
| Embedding PC8 from quality | 0.038 | 0.026 | 0.019 |
| Embedding PC9 from quality | 0.034 | 0.025 | 0.006 |
| Embedding PC10 from quality | -0.020 | 0.007 | 0.014 |
| Embedding PC11 from quality | 0.040 | 0.017 | -0.013 |
| Embedding PC12 from quality | 0.038 | 0.012 | 0.002 |
| Embedding PC13 from quality | -0.000 | 0.021 | 0.000 |
| Embedding PC14 from quality | 0.002 | 0.003 | 0.015 |
| Embedding PC15 from quality | 0.002 | 0.010 | 0.019 |
| Embedding PC16 from quality | 0.014 | -0.012 | 0.007 |
| Embedding PC17 from quality | -0.002 | 0.015 | 0.002 |
| Embedding PC18 from quality | 0.027 | 0.010 | 0.019 |
| Embedding PC19 from quality | 0.004 | 0.014 | 0.011 |
| Embedding PC20 from quality | 0.019 | 0.003 | -0.000 |

#### Channel leakage · grandfather

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.829 | 0.659 | 0.547 |
| Quality from embedding · snr_db | 0.852 | 0.668 | 0.567 |
| Quality from embedding · bandwidth_hz | 0.373 | 0.515 | 0.230 |
| Quality from embedding · noise_tilt_db_per_octave | 0.236 | 0.458 | 0.140 |
| Quality from embedding · clipping_fraction | 0.009 | 0.543 | 0.003 |
| Quality from embedding · dc_offset_fs | 0.000 | 0.245 | 0.000 |
| Quality from embedding · hum_50_db | -0.002 | 0.463 | -0.006 |
| Quality from embedding · hum_60_db | 0.157 | 0.526 | 0.121 |
| Quality from embedding · modulation_ratio_db | 0.556 | 0.760 | 0.444 |
| Quality from embedding · speech_level_dbfs | 0.196 | 0.411 | 0.161 |
| Quality from embedding · log2_original_rate_khz | 0.047 | 0.550 | 0.040 |
| Embedding PC1 from quality | 0.388 | 0.023 | 0.028 |
| Embedding PC2 from quality | 0.415 | 0.353 | 0.048 |
| Embedding PC3 from quality | 0.234 | 0.340 | 0.032 |
| Embedding PC4 from quality | 0.011 | 0.063 | 0.021 |
| Embedding PC5 from quality | 0.127 | 0.220 | 0.015 |
| Embedding PC6 from quality | 0.051 | 0.009 | 0.004 |
| Embedding PC7 from quality | 0.092 | 0.111 | 0.005 |
| Embedding PC8 from quality | 0.025 | 0.041 | 0.008 |
| Embedding PC9 from quality | 0.036 | 0.035 | 0.036 |
| Embedding PC10 from quality | 0.003 | 0.006 | 0.021 |
| Embedding PC11 from quality | 0.016 | 0.059 | 0.014 |
| Embedding PC12 from quality | 0.033 | 0.030 | 0.007 |
| Embedding PC13 from quality | 0.024 | 0.019 | -0.003 |
| Embedding PC14 from quality | 0.019 | 0.039 | 0.014 |
| Embedding PC15 from quality | 0.005 | 0.017 | 0.017 |
| Embedding PC16 from quality | 0.012 | 0.016 | 0.009 |
| Embedding PC17 from quality | 0.004 | -0.002 | 0.006 |
| Embedding PC18 from quality | 0.027 | 0.016 | 0.009 |
| Embedding PC19 from quality | 0.012 | 0.020 | 0.011 |
| Embedding PC20 from quality | 0.012 | 0.013 | 0.013 |

#### Channel leakage · rainbow

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.786 | 0.455 | 0.362 |
| Quality from embedding · snr_db | 0.804 | 0.458 | 0.360 |
| Quality from embedding · bandwidth_hz | 0.340 | 0.234 | 0.150 |
| Quality from embedding · noise_tilt_db_per_octave | 0.216 | 0.296 | 0.042 |
| Quality from embedding · clipping_fraction | 0.001 | 0.008 | -0.001 |
| Quality from embedding · dc_offset_fs | -0.000 | -0.009 | 0.000 |
| Quality from embedding · hum_50_db | -0.009 | 0.421 | -0.007 |
| Quality from embedding · hum_60_db | 0.094 | 0.411 | 0.035 |
| Quality from embedding · modulation_ratio_db | 0.374 | 0.621 | 0.225 |
| Quality from embedding · speech_level_dbfs | 0.226 | 0.241 | 0.144 |
| Quality from embedding · log2_original_rate_khz | 0.028 | 0.562 | 0.024 |
| Embedding PC1 from quality | 0.351 | 0.011 | -0.047 |
| Embedding PC2 from quality | 0.272 | 0.007 | 0.063 |
| Embedding PC3 from quality | 0.163 | 0.204 | 0.023 |
| Embedding PC4 from quality | -0.029 | 0.044 | 0.005 |
| Embedding PC5 from quality | 0.047 | 0.006 | -0.034 |
| Embedding PC6 from quality | 0.058 | 0.014 | -0.013 |
| Embedding PC7 from quality | 0.017 | -0.009 | -0.027 |
| Embedding PC8 from quality | 0.057 | 0.013 | -0.003 |
| Embedding PC9 from quality | -0.003 | 0.009 | -0.006 |
| Embedding PC10 from quality | -0.019 | 0.002 | 0.007 |
| Embedding PC11 from quality | 0.026 | 0.022 | -0.018 |
| Embedding PC12 from quality | 0.052 | 0.046 | -0.043 |
| Embedding PC13 from quality | 0.001 | 0.011 | 0.009 |
| Embedding PC14 from quality | -0.055 | 0.011 | 0.017 |
| Embedding PC15 from quality | 0.005 | 0.007 | -0.006 |
| Embedding PC16 from quality | 0.012 | 0.027 | 0.004 |
| Embedding PC17 from quality | -0.004 | -0.032 | -0.007 |
| Embedding PC18 from quality | 0.028 | -0.035 | 0.007 |
| Embedding PC19 from quality | 0.006 | 0.003 | -0.005 |
| Embedding PC20 from quality | 0.005 | -0.005 | -0.003 |


| Method | kNN-10 overlap with pc10 | kNN-10 overlap with pc10+raw | CCA canonical correlations with pc10 |
| --- | --- | --- | --- |
| original | 0.046 | 0.054 | 0.851, 0.773, 0.759, 0.678, 0.607, 0.572, 0.501, 0.425, 0.272, 0.171 |
| residual | 0.035 | 0.041 | 0.814, 0.704, 0.642, 0.591, 0.576, 0.505, 0.377, 0.363, 0.240, 0.164 |
| nap | 0.028 | 0.033 | 0.707, 0.663, 0.644, 0.586, 0.431, 0.405, 0.334, 0.251, 0.224, 0.166 |


| Acoustic comparison · held-out R² | original | residual | nap |
| --- | --- | --- | --- |
| Explorer PC1 from embedding | 0.465 | 0.466 | 0.405 |
| Explorer PC2 from embedding | 0.676 | 0.663 | 0.626 |
| Explorer PC3 from embedding | 0.495 | 0.461 | 0.477 |
| Explorer PC4 from embedding | 0.571 | 0.319 | 0.348 |
| Explorer PC5 from embedding | 0.418 | 0.308 | 0.377 |
| Explorer PC6 from embedding | 0.551 | 0.498 | 0.515 |
| Explorer PC7 from embedding | 0.546 | 0.488 | 0.511 |
| Explorer PC8 from embedding | 0.375 | 0.294 | 0.300 |
| Explorer PC9 from embedding | 0.264 | 0.190 | 0.213 |
| Explorer PC10 from embedding | 0.010 | 0.006 | 0.019 |
| Pitch, mean (Hz) from embedding | 0.587 | 0.553 | 0.583 |
| Pitch, variation from embedding | 0.488 | 0.478 | 0.445 |
| Pitch, 20th percentile (Hz) from embedding | 0.621 | 0.582 | 0.601 |
| Pitch, median (Hz) from embedding | 0.708 | 0.655 | 0.688 |
| Pitch, 80th percentile (Hz) from embedding | 0.538 | 0.510 | 0.539 |
| Pitch, 20–80 range (st) from embedding | 0.475 | 0.454 | 0.460 |
| Pitch, rising slope (st) from embedding | 0.144 | 0.136 | 0.127 |
| Pitch, rising slope variation (st) from embedding | 0.044 | 0.031 | 0.045 |
| Pitch, falling slope (st) from embedding | 0.130 | 0.085 | 0.115 |
| Pitch, falling slope variation (st) from embedding | 0.014 | 0.008 | 0.010 |
| Loudness, mean † from embedding | 0.535 | 0.374 | 0.461 |
| Loudness, variation from embedding | 0.711 | 0.457 | 0.507 |
| Loudness, 20th percentile † from embedding | 0.710 | 0.352 | 0.407 |
| Loudness, median † from embedding | 0.533 | 0.360 | 0.470 |
| Loudness, 80th percentile † from embedding | 0.540 | 0.391 | 0.459 |
| Loudness, 20–80 range † from embedding | 0.559 | 0.381 | 0.444 |
| Loudness, rising slope † from embedding | 0.441 | 0.363 | 0.394 |
| Loudness, rising slope variation † from embedding | 0.319 | 0.286 | 0.283 |
| Loudness, falling slope † from embedding | 0.503 | 0.402 | 0.437 |
| Loudness, falling slope variation † from embedding | 0.392 | 0.348 | 0.355 |
| Spectral flux, mean from embedding | 0.459 | 0.294 | 0.389 |
| Spectral flux, variation from embedding | 0.625 | 0.479 | 0.496 |
| MFCC 1, mean from embedding | 0.328 | 0.363 | 0.300 |
| MFCC 1, variation from embedding | 0.304 | 0.251 | 0.221 |
| MFCC 2, mean from embedding | 0.395 | 0.359 | 0.375 |
| MFCC 2, variation from embedding | -0.000 | 0.000 | -0.001 |
| MFCC 3, mean from embedding | 0.327 | 0.306 | 0.292 |
| MFCC 3, variation from embedding | -0.001 | 0.001 | 0.002 |
| MFCC 4, mean from embedding | 0.492 | 0.487 | 0.495 |
| MFCC 4, variation from embedding | -0.001 | -0.007 | -0.000 |
| Jitter, mean from embedding | 0.266 | 0.211 | 0.232 |
| Jitter, variation from embedding | 0.051 | 0.023 | 0.045 |
| Shimmer, mean (dB) from embedding | 0.548 | 0.464 | 0.481 |
| Shimmer, variation from embedding | 0.578 | 0.535 | 0.522 |
| Harmonics-to-noise, mean (dB) from embedding | 0.591 | 0.557 | 0.548 |
| Harmonics-to-noise, variation from embedding | 0.394 | 0.331 | 0.326 |
| H1–H2, mean (dB) from embedding | 0.243 | 0.213 | 0.235 |
| H1–H2, variation from embedding | -0.001 | 0.005 | -0.014 |
| H1–A3, mean (dB) from embedding | 0.413 | 0.420 | 0.401 |
| H1–A3, variation from embedding | 0.371 | 0.300 | 0.322 |
| F1, mean (Hz) from embedding | 0.262 | 0.228 | 0.251 |
| F1, variation from embedding | 0.369 | 0.342 | 0.353 |
| F1 bandwidth, mean (Hz) from embedding | 0.295 | 0.307 | 0.301 |
| F1 bandwidth, variation from embedding | 0.362 | 0.348 | 0.341 |
| F1 level re F0, mean (dB) from embedding | 0.611 | 0.495 | 0.524 |
| F1 level re F0, variation from embedding | 0.610 | 0.500 | 0.528 |
| F2, mean (Hz) from embedding | 0.291 | 0.293 | 0.284 |
| F2, variation from embedding | 0.287 | 0.270 | 0.264 |
| F2 bandwidth, mean (Hz) from embedding | 0.233 | 0.206 | 0.227 |
| F2 bandwidth, variation from embedding | 0.294 | 0.304 | 0.286 |
| F2 level re F0, mean (dB) from embedding | 0.662 | 0.541 | 0.572 |
| F2 level re F0, variation from embedding | 0.671 | 0.569 | 0.591 |
| F3, mean (Hz) from embedding | 0.310 | 0.312 | 0.295 |
| F3, variation from embedding | 0.261 | 0.216 | 0.254 |
| F3 bandwidth, mean (Hz) from embedding | 0.093 | 0.063 | 0.093 |
| F3 bandwidth, variation from embedding | 0.160 | 0.163 | 0.152 |
| F3 level re F0, mean (dB) from embedding | 0.652 | 0.535 | 0.564 |
| F3 level re F0, variation from embedding | 0.640 | 0.555 | 0.568 |
| Alpha ratio, voiced, mean (dB) from embedding | 0.454 | 0.450 | 0.431 |
| Alpha ratio, voiced, variation from embedding | 0.307 | 0.253 | 0.242 |
| Hammarberg index, voiced, mean from embedding | 0.440 | 0.472 | 0.427 |
| Hammarberg index, voiced, variation from embedding | 0.408 | 0.399 | 0.362 |
| Slope 0–500 Hz, voiced, mean from embedding | 0.485 | 0.428 | 0.415 |
| Slope 0–500 Hz, voiced, variation from embedding | 0.402 | 0.321 | 0.363 |
| Slope 500–1500 Hz, voiced, mean from embedding | 0.347 | 0.332 | 0.334 |
| Slope 500–1500 Hz, voiced, variation from embedding | 0.195 | 0.148 | 0.176 |
| Spectral flux, voiced, mean from embedding | 0.403 | 0.301 | 0.358 |
| Spectral flux, voiced, variation from embedding | 0.398 | 0.380 | 0.391 |
| MFCC 1, voiced, mean from embedding | 0.402 | 0.435 | 0.377 |
| MFCC 1, voiced, variation from embedding | 0.410 | 0.355 | 0.334 |
| MFCC 2, voiced, mean from embedding | 0.486 | 0.419 | 0.479 |
| MFCC 2, voiced, variation from embedding | -0.004 | -0.001 | -0.002 |
| MFCC 3, voiced, mean from embedding | 0.335 | 0.326 | 0.302 |
| MFCC 3, voiced, variation from embedding | 0.000 | 0.000 | 0.001 |
| MFCC 4, voiced, mean from embedding | 0.499 | 0.512 | 0.498 |
| MFCC 4, voiced, variation from embedding | -0.013 | 0.001 | -0.003 |
| Alpha ratio, unvoiced, mean (dB) from embedding | 0.398 | 0.414 | 0.354 |
| Hammarberg index, unvoiced, mean from embedding | 0.323 | 0.360 | 0.307 |
| Slope 0–500 Hz, unvoiced, mean from embedding | 0.673 | 0.434 | 0.499 |
| Slope 500–1500 Hz, unvoiced, mean from embedding | 0.487 | 0.300 | 0.296 |
| Spectral flux, unvoiced, mean from embedding | 0.382 | 0.319 | 0.288 |
| Loudness peaks per second from embedding | 0.687 | 0.288 | 0.373 |
| Voiced segments per second from embedding | 0.570 | 0.327 | 0.328 |
| Voiced segment length, mean (s) from embedding | 0.626 | 0.454 | 0.457 |
| Voiced segment length, SD (s) from embedding | 0.487 | 0.350 | 0.354 |
| Unvoiced segment length, mean (s) from embedding | 0.637 | 0.454 | 0.456 |
| Unvoiced segment length, SD (s) from embedding | 0.560 | 0.371 | 0.360 |
| Equivalent sound level (dB) † from embedding | 0.367 | 0.262 | 0.278 |
| Embedding PC1 from pc10+raw | 0.628 | 0.294 | 0.295 |
| Embedding PC2 from pc10+raw | 0.482 | 0.209 | 0.359 |
| Embedding PC3 from pc10+raw | 0.419 | 0.162 | 0.294 |
| Embedding PC4 from pc10+raw | 0.301 | 0.169 | 0.335 |
| Embedding PC5 from pc10+raw | 0.406 | 0.237 | 0.233 |
| Embedding PC6 from pc10+raw | 0.322 | 0.224 | 0.262 |
| Embedding PC7 from pc10+raw | 0.344 | 0.291 | 0.247 |
| Embedding PC8 from pc10+raw | 0.337 | 0.084 | 0.254 |
| Embedding PC9 from pc10+raw | 0.239 | 0.201 | 0.224 |
| Embedding PC10 from pc10+raw | 0.258 | 0.207 | 0.210 |
| Embedding PC11 from pc10+raw | 0.372 | 0.115 | 0.195 |
| Embedding PC12 from pc10+raw | 0.244 | 0.153 | 0.103 |
| Embedding PC13 from pc10+raw | 0.165 | 0.082 | 0.161 |
| Embedding PC14 from pc10+raw | 0.105 | 0.068 | 0.185 |
| Embedding PC15 from pc10+raw | 0.171 | 0.158 | 0.209 |
| Embedding PC16 from pc10+raw | 0.187 | 0.116 | 0.086 |
| Embedding PC17 from pc10+raw | 0.122 | 0.133 | 0.098 |
| Embedding PC18 from pc10+raw | 0.225 | 0.163 | 0.157 |
| Embedding PC19 from pc10+raw | 0.121 | 0.112 | 0.041 |
| Embedding PC20 from pc10+raw | 0.138 | 0.157 | 0.110 |

## wavlm-base-plus-late

Mean of mean/std-pooled hidden layers 9–12.

NAP removed 8 directions in the full-data fit. The five outer folds used 6, 6, 11, 2, 6 directions.

Speaker identification uses cosine and averages both directions. Held-out galleries contained 171–172 paired speakers. The full gallery is descriptive. Microphone and room may be shared across a speaker’s readings.


| Method | Held-out rank-1 | Held-out MRR | Full-gallery rank-1 | Full-gallery MRR |
| --- | --- | --- | --- | --- |
| original | 0.802 | 0.861 | 0.688 | 0.758 |
| residual | 0.733 | 0.808 | 0.588 | 0.671 |
| nap | 0.789 | 0.856 | 0.584 | 0.676 |

#### Channel leakage · pooled

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.864 | 0.281 | 0.314 |
| Quality from embedding · snr_db | 0.883 | 0.273 | 0.299 |
| Quality from embedding · bandwidth_hz | 0.396 | 0.271 | 0.161 |
| Quality from embedding · noise_tilt_db_per_octave | 0.251 | 0.392 | 0.095 |
| Quality from embedding · clipping_fraction | -0.000 | 0.204 | -0.005 |
| Quality from embedding · dc_offset_fs | 0.000 | 0.056 | 0.000 |
| Quality from embedding · hum_50_db | -0.000 | 0.350 | -0.002 |
| Quality from embedding · hum_60_db | 0.238 | 0.439 | 0.125 |
| Quality from embedding · modulation_ratio_db | 0.538 | 0.259 | 0.219 |
| Quality from embedding · speech_level_dbfs | 0.170 | 0.294 | 0.118 |
| Quality from embedding · log2_original_rate_khz | 0.036 | 0.559 | 0.014 |
| Embedding PC1 from quality | 0.454 | 0.015 | 0.023 |
| Embedding PC2 from quality | 0.372 | 0.006 | 0.044 |
| Embedding PC3 from quality | 0.190 | 0.264 | 0.027 |
| Embedding PC4 from quality | 0.024 | 0.115 | 0.036 |
| Embedding PC5 from quality | 0.085 | 0.013 | 0.010 |
| Embedding PC6 from quality | 0.081 | -0.015 | -0.001 |
| Embedding PC7 from quality | 0.086 | 0.218 | 0.004 |
| Embedding PC8 from quality | 0.039 | 0.011 | -0.000 |
| Embedding PC9 from quality | 0.025 | 0.036 | 0.014 |
| Embedding PC10 from quality | 0.020 | 0.004 | 0.014 |
| Embedding PC11 from quality | 0.015 | 0.016 | 0.001 |
| Embedding PC12 from quality | -0.002 | 0.009 | 0.003 |
| Embedding PC13 from quality | 0.035 | 0.012 | 0.003 |
| Embedding PC14 from quality | -0.001 | 0.023 | -0.041 |
| Embedding PC15 from quality | 0.007 | 0.007 | 0.002 |
| Embedding PC16 from quality | 0.001 | 0.013 | 0.001 |
| Embedding PC17 from quality | 0.013 | 0.015 | 0.015 |
| Embedding PC18 from quality | 0.005 | 0.008 | 0.010 |
| Embedding PC19 from quality | -0.001 | 0.002 | -0.003 |
| Embedding PC20 from quality | 0.015 | -0.009 | -0.002 |

#### Channel leakage · grandfather

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.839 | 0.779 | 0.662 |
| Quality from embedding · snr_db | 0.864 | 0.796 | 0.701 |
| Quality from embedding · bandwidth_hz | 0.376 | 0.586 | 0.238 |
| Quality from embedding · noise_tilt_db_per_octave | 0.230 | 0.480 | 0.153 |
| Quality from embedding · clipping_fraction | 0.009 | 0.534 | -0.002 |
| Quality from embedding · dc_offset_fs | -0.000 | 0.164 | 0.001 |
| Quality from embedding · hum_50_db | 0.001 | 0.496 | -0.003 |
| Quality from embedding · hum_60_db | 0.238 | 0.492 | 0.130 |
| Quality from embedding · modulation_ratio_db | 0.555 | 0.824 | 0.475 |
| Quality from embedding · speech_level_dbfs | 0.138 | 0.429 | 0.094 |
| Quality from embedding · log2_original_rate_khz | 0.041 | 0.517 | 0.022 |
| Embedding PC1 from quality | 0.294 | 0.027 | 0.024 |
| Embedding PC2 from quality | 0.570 | 0.291 | 0.031 |
| Embedding PC3 from quality | 0.240 | 0.295 | 0.039 |
| Embedding PC4 from quality | 0.016 | 0.161 | -0.036 |
| Embedding PC5 from quality | 0.159 | 0.020 | 0.014 |
| Embedding PC6 from quality | 0.021 | 0.015 | 0.003 |
| Embedding PC7 from quality | 0.051 | 0.002 | 0.002 |
| Embedding PC8 from quality | 0.069 | 0.160 | 0.021 |
| Embedding PC9 from quality | 0.025 | 0.006 | -0.005 |
| Embedding PC10 from quality | 0.016 | 0.089 | 0.054 |
| Embedding PC11 from quality | -0.055 | 0.028 | 0.007 |
| Embedding PC12 from quality | 0.015 | 0.033 | 0.005 |
| Embedding PC13 from quality | 0.015 | 0.029 | 0.009 |
| Embedding PC14 from quality | 0.012 | 0.038 | 0.007 |
| Embedding PC15 from quality | 0.010 | 0.014 | 0.012 |
| Embedding PC16 from quality | 0.003 | 0.069 | 0.007 |
| Embedding PC17 from quality | 0.001 | 0.015 | 0.002 |
| Embedding PC18 from quality | 0.006 | 0.019 | 0.012 |
| Embedding PC19 from quality | 0.012 | 0.018 | -0.020 |
| Embedding PC20 from quality | 0.009 | 0.006 | 0.011 |

#### Channel leakage · rainbow

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.804 | 0.577 | 0.468 |
| Quality from embedding · snr_db | 0.830 | 0.608 | 0.490 |
| Quality from embedding · bandwidth_hz | 0.338 | 0.266 | 0.146 |
| Quality from embedding · noise_tilt_db_per_octave | 0.227 | 0.352 | 0.069 |
| Quality from embedding · clipping_fraction | 0.001 | -0.005 | -0.001 |
| Quality from embedding · dc_offset_fs | 0.000 | -0.077 | 0.001 |
| Quality from embedding · hum_50_db | -0.000 | 0.417 | -0.003 |
| Quality from embedding · hum_60_db | 0.128 | 0.382 | 0.053 |
| Quality from embedding · modulation_ratio_db | 0.371 | 0.726 | 0.274 |
| Quality from embedding · speech_level_dbfs | 0.159 | 0.199 | 0.091 |
| Quality from embedding · log2_original_rate_khz | 0.013 | 0.536 | 0.006 |
| Embedding PC1 from quality | 0.322 | 0.018 | 0.014 |
| Embedding PC2 from quality | 0.318 | -0.064 | 0.041 |
| Embedding PC3 from quality | 0.156 | 0.201 | 0.011 |
| Embedding PC4 from quality | 0.015 | 0.210 | 0.002 |
| Embedding PC5 from quality | 0.058 | 0.019 | -0.008 |
| Embedding PC6 from quality | 0.034 | 0.023 | 0.000 |
| Embedding PC7 from quality | 0.026 | 0.002 | -0.004 |
| Embedding PC8 from quality | 0.019 | 0.017 | -0.002 |
| Embedding PC9 from quality | -0.004 | 0.030 | 0.030 |
| Embedding PC10 from quality | 0.017 | 0.010 | -0.004 |
| Embedding PC11 from quality | 0.027 | 0.012 | 0.006 |
| Embedding PC12 from quality | -0.006 | 0.047 | 0.003 |
| Embedding PC13 from quality | 0.039 | 0.022 | -0.005 |
| Embedding PC14 from quality | -0.004 | 0.002 | -0.015 |
| Embedding PC15 from quality | -0.001 | 0.025 | 0.008 |
| Embedding PC16 from quality | 0.002 | 0.008 | -0.007 |
| Embedding PC17 from quality | 0.009 | 0.010 | -0.035 |
| Embedding PC18 from quality | 0.004 | 0.012 | 0.011 |
| Embedding PC19 from quality | -0.015 | 0.002 | 0.009 |
| Embedding PC20 from quality | 0.000 | -0.011 | 0.012 |


| Method | kNN-10 overlap with pc10 | kNN-10 overlap with pc10+raw | CCA canonical correlations with pc10 |
| --- | --- | --- | --- |
| original | 0.037 | 0.045 | 0.849, 0.753, 0.731, 0.632, 0.579, 0.497, 0.370, 0.332, 0.180, 0.135 |
| residual | 0.030 | 0.036 | 0.762, 0.624, 0.605, 0.553, 0.535, 0.398, 0.321, 0.311, 0.147, 0.091 |
| nap | 0.025 | 0.029 | 0.663, 0.648, 0.581, 0.546, 0.365, 0.350, 0.307, 0.233, 0.175, 0.137 |


| Acoustic comparison · held-out R² | original | residual | nap |
| --- | --- | --- | --- |
| Explorer PC1 from embedding | 0.341 | 0.377 | 0.322 |
| Explorer PC2 from embedding | 0.523 | 0.500 | 0.465 |
| Explorer PC3 from embedding | 0.345 | 0.297 | 0.333 |
| Explorer PC4 from embedding | 0.516 | 0.273 | 0.300 |
| Explorer PC5 from embedding | 0.314 | 0.210 | 0.261 |
| Explorer PC6 from embedding | 0.340 | 0.276 | 0.302 |
| Explorer PC7 from embedding | 0.433 | 0.371 | 0.379 |
| Explorer PC8 from embedding | 0.288 | 0.187 | 0.217 |
| Explorer PC9 from embedding | 0.157 | 0.098 | 0.102 |
| Explorer PC10 from embedding | -0.001 | -0.008 | 0.004 |
| Pitch, mean (Hz) from embedding | 0.386 | 0.372 | 0.381 |
| Pitch, variation from embedding | 0.401 | 0.360 | 0.366 |
| Pitch, 20th percentile (Hz) from embedding | 0.383 | 0.348 | 0.372 |
| Pitch, median (Hz) from embedding | 0.482 | 0.465 | 0.481 |
| Pitch, 80th percentile (Hz) from embedding | 0.364 | 0.364 | 0.383 |
| Pitch, 20–80 range (st) from embedding | 0.335 | 0.316 | 0.340 |
| Pitch, rising slope (st) from embedding | 0.114 | 0.099 | 0.110 |
| Pitch, rising slope variation (st) from embedding | 0.034 | 0.020 | 0.037 |
| Pitch, falling slope (st) from embedding | 0.084 | 0.062 | 0.061 |
| Pitch, falling slope variation (st) from embedding | 0.006 | 0.007 | -0.001 |
| Loudness, mean † from embedding | 0.478 | 0.322 | 0.389 |
| Loudness, variation from embedding | 0.681 | 0.342 | 0.424 |
| Loudness, 20th percentile † from embedding | 0.719 | 0.273 | 0.359 |
| Loudness, median † from embedding | 0.475 | 0.287 | 0.386 |
| Loudness, 80th percentile † from embedding | 0.475 | 0.340 | 0.379 |
| Loudness, 20–80 range † from embedding | 0.485 | 0.323 | 0.365 |
| Loudness, rising slope † from embedding | 0.382 | 0.312 | 0.332 |
| Loudness, rising slope variation † from embedding | 0.261 | 0.226 | 0.240 |
| Loudness, falling slope † from embedding | 0.438 | 0.351 | 0.379 |
| Loudness, falling slope variation † from embedding | 0.353 | 0.313 | 0.319 |
| Spectral flux, mean from embedding | 0.402 | 0.255 | 0.323 |
| Spectral flux, variation from embedding | 0.551 | 0.369 | 0.401 |
| MFCC 1, mean from embedding | 0.211 | 0.246 | 0.188 |
| MFCC 1, variation from embedding | 0.232 | 0.198 | 0.168 |
| MFCC 2, mean from embedding | 0.234 | 0.206 | 0.236 |
| MFCC 2, variation from embedding | 0.001 | -0.001 | -0.002 |
| MFCC 3, mean from embedding | 0.135 | 0.123 | 0.131 |
| MFCC 3, variation from embedding | -0.001 | 0.004 | 0.002 |
| MFCC 4, mean from embedding | 0.300 | 0.300 | 0.290 |
| MFCC 4, variation from embedding | -0.003 | -0.006 | 0.000 |
| Jitter, mean from embedding | 0.147 | 0.122 | 0.124 |
| Jitter, variation from embedding | 0.036 | 0.024 | 0.036 |
| Shimmer, mean (dB) from embedding | 0.476 | 0.406 | 0.414 |
| Shimmer, variation from embedding | 0.511 | 0.467 | 0.452 |
| Harmonics-to-noise, mean (dB) from embedding | 0.458 | 0.429 | 0.442 |
| Harmonics-to-noise, variation from embedding | 0.317 | 0.272 | 0.285 |
| H1–H2, mean (dB) from embedding | 0.108 | 0.106 | 0.123 |
| H1–H2, variation from embedding | 0.010 | 0.011 | 0.001 |
| H1–A3, mean (dB) from embedding | 0.260 | 0.315 | 0.264 |
| H1–A3, variation from embedding | 0.247 | 0.199 | 0.211 |
| F1, mean (Hz) from embedding | 0.132 | 0.108 | 0.120 |
| F1, variation from embedding | 0.260 | 0.241 | 0.257 |
| F1 bandwidth, mean (Hz) from embedding | 0.125 | 0.143 | 0.117 |
| F1 bandwidth, variation from embedding | 0.262 | 0.271 | 0.258 |
| F1 level re F0, mean (dB) from embedding | 0.578 | 0.433 | 0.458 |
| F1 level re F0, variation from embedding | 0.560 | 0.424 | 0.456 |
| F2, mean (Hz) from embedding | 0.126 | 0.146 | 0.131 |
| F2, variation from embedding | 0.210 | 0.195 | 0.202 |
| F2 bandwidth, mean (Hz) from embedding | 0.135 | 0.123 | 0.143 |
| F2 bandwidth, variation from embedding | 0.154 | 0.174 | 0.159 |
| F2 level re F0, mean (dB) from embedding | 0.617 | 0.472 | 0.506 |
| F2 level re F0, variation from embedding | 0.611 | 0.471 | 0.508 |
| F3, mean (Hz) from embedding | 0.178 | 0.187 | 0.189 |
| F3, variation from embedding | 0.157 | 0.116 | 0.158 |
| F3 bandwidth, mean (Hz) from embedding | 0.033 | 0.025 | 0.042 |
| F3 bandwidth, variation from embedding | 0.085 | 0.068 | 0.088 |
| F3 level re F0, mean (dB) from embedding | 0.605 | 0.480 | 0.491 |
| F3 level re F0, variation from embedding | 0.573 | 0.483 | 0.484 |
| Alpha ratio, voiced, mean (dB) from embedding | 0.325 | 0.347 | 0.311 |
| Alpha ratio, voiced, variation from embedding | 0.249 | 0.212 | 0.187 |
| Hammarberg index, voiced, mean from embedding | 0.309 | 0.377 | 0.306 |
| Hammarberg index, voiced, variation from embedding | 0.274 | 0.294 | 0.245 |
| Slope 0–500 Hz, voiced, mean from embedding | 0.352 | 0.271 | 0.257 |
| Slope 0–500 Hz, voiced, variation from embedding | 0.302 | 0.211 | 0.235 |
| Slope 500–1500 Hz, voiced, mean from embedding | 0.028 | 0.058 | 0.036 |
| Slope 500–1500 Hz, voiced, variation from embedding | 0.056 | 0.057 | 0.051 |
| Spectral flux, voiced, mean from embedding | 0.326 | 0.254 | 0.285 |
| Spectral flux, voiced, variation from embedding | 0.338 | 0.328 | 0.329 |
| MFCC 1, voiced, mean from embedding | 0.240 | 0.301 | 0.239 |
| MFCC 1, voiced, variation from embedding | 0.297 | 0.269 | 0.254 |
| MFCC 2, voiced, mean from embedding | 0.310 | 0.242 | 0.307 |
| MFCC 2, voiced, variation from embedding | -0.006 | -0.001 | -0.001 |
| MFCC 3, voiced, mean from embedding | 0.100 | 0.096 | 0.101 |
| MFCC 3, voiced, variation from embedding | -0.001 | 0.000 | 0.002 |
| MFCC 4, voiced, mean from embedding | 0.265 | 0.282 | 0.268 |
| MFCC 4, voiced, variation from embedding | -0.006 | -0.002 | -0.004 |
| Alpha ratio, unvoiced, mean (dB) from embedding | 0.340 | 0.379 | 0.312 |
| Hammarberg index, unvoiced, mean from embedding | 0.256 | 0.302 | 0.255 |
| Slope 0–500 Hz, unvoiced, mean from embedding | 0.660 | 0.360 | 0.425 |
| Slope 500–1500 Hz, unvoiced, mean from embedding | 0.359 | 0.182 | 0.167 |
| Spectral flux, unvoiced, mean from embedding | 0.297 | 0.210 | 0.205 |
| Loudness peaks per second from embedding | 0.655 | 0.239 | 0.349 |
| Voiced segments per second from embedding | 0.563 | 0.325 | 0.327 |
| Voiced segment length, mean (s) from embedding | 0.568 | 0.418 | 0.433 |
| Voiced segment length, SD (s) from embedding | 0.478 | 0.352 | 0.367 |
| Unvoiced segment length, mean (s) from embedding | 0.631 | 0.450 | 0.424 |
| Unvoiced segment length, SD (s) from embedding | 0.579 | 0.371 | 0.386 |
| Equivalent sound level (dB) † from embedding | 0.322 | 0.197 | 0.210 |
| Embedding PC1 from pc10+raw | 0.563 | 0.287 | 0.173 |
| Embedding PC2 from pc10+raw | 0.541 | 0.213 | 0.300 |
| Embedding PC3 from pc10+raw | 0.393 | 0.163 | 0.285 |
| Embedding PC4 from pc10+raw | 0.287 | 0.133 | 0.209 |
| Embedding PC5 from pc10+raw | 0.323 | 0.207 | 0.219 |
| Embedding PC6 from pc10+raw | 0.365 | 0.242 | 0.221 |
| Embedding PC7 from pc10+raw | 0.245 | 0.112 | 0.294 |
| Embedding PC8 from pc10+raw | 0.285 | 0.100 | 0.208 |
| Embedding PC9 from pc10+raw | 0.198 | 0.187 | 0.165 |
| Embedding PC10 from pc10+raw | 0.276 | 0.160 | 0.085 |
| Embedding PC11 from pc10+raw | 0.197 | 0.100 | 0.092 |
| Embedding PC12 from pc10+raw | 0.170 | 0.151 | 0.204 |
| Embedding PC13 from pc10+raw | 0.173 | 0.168 | 0.107 |
| Embedding PC14 from pc10+raw | 0.137 | 0.048 | 0.106 |
| Embedding PC15 from pc10+raw | 0.108 | 0.077 | 0.105 |
| Embedding PC16 from pc10+raw | 0.105 | 0.078 | 0.050 |
| Embedding PC17 from pc10+raw | 0.046 | 0.080 | 0.039 |
| Embedding PC18 from pc10+raw | 0.046 | 0.063 | 0.063 |
| Embedding PC19 from pc10+raw | 0.082 | 0.052 | 0.114 |
| Embedding PC20 from pc10+raw | 0.063 | 0.068 | 0.056 |

## wavlm-base-plus-sv

Speaker embedding head.

NAP removed 8 directions in the full-data fit. The five outer folds used 4, 6, 2, 2, 4 directions.

Speaker identification uses cosine and averages both directions. Held-out galleries contained 171–172 paired speakers. The full gallery is descriptive. Microphone and room may be shared across a speaker’s readings.


| Method | Held-out rank-1 | Held-out MRR | Full-gallery rank-1 | Full-gallery MRR |
| --- | --- | --- | --- | --- |
| original | 0.972 | 0.983 | 0.937 | 0.958 |
| residual | 0.928 | 0.952 | 0.865 | 0.904 |
| nap | 0.964 | 0.977 | 0.937 | 0.957 |

#### Channel leakage · pooled

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.288 | 0.095 | 0.125 |
| Quality from embedding · snr_db | 0.311 | 0.091 | 0.148 |
| Quality from embedding · bandwidth_hz | 0.108 | 0.167 | 0.053 |
| Quality from embedding · noise_tilt_db_per_octave | 0.018 | 0.102 | 0.018 |
| Quality from embedding · clipping_fraction | -0.000 | 0.246 | 0.000 |
| Quality from embedding · dc_offset_fs | 0.000 | 0.266 | -0.010 |
| Quality from embedding · hum_50_db | -0.008 | 0.178 | -0.003 |
| Quality from embedding · hum_60_db | -0.002 | 0.276 | -0.001 |
| Quality from embedding · modulation_ratio_db | 0.245 | 0.059 | 0.062 |
| Quality from embedding · speech_level_dbfs | 0.020 | 0.087 | 0.008 |
| Quality from embedding · log2_original_rate_khz | 0.007 | 0.514 | 0.002 |
| Embedding PC1 from quality | 0.006 | 0.130 | -0.001 |
| Embedding PC2 from quality | 0.033 | 0.055 | -0.005 |
| Embedding PC3 from quality | -0.000 | 0.036 | 0.004 |
| Embedding PC4 from quality | 0.003 | 0.015 | -0.000 |
| Embedding PC5 from quality | 0.002 | 0.009 | -0.001 |
| Embedding PC6 from quality | 0.000 | 0.009 | -0.015 |
| Embedding PC7 from quality | -0.004 | 0.018 | -0.033 |
| Embedding PC8 from quality | 0.005 | 0.062 | -0.000 |
| Embedding PC9 from quality | -0.033 | -0.051 | -0.001 |
| Embedding PC10 from quality | 0.006 | 0.043 | 0.000 |
| Embedding PC11 from quality | 0.013 | 0.013 | -0.011 |
| Embedding PC12 from quality | -0.001 | -0.006 | -0.003 |
| Embedding PC13 from quality | -0.011 | -0.006 | -0.004 |
| Embedding PC14 from quality | 0.003 | -0.006 | -0.001 |
| Embedding PC15 from quality | -0.001 | 0.013 | -0.000 |
| Embedding PC16 from quality | 0.008 | 0.026 | 0.001 |
| Embedding PC17 from quality | 0.012 | 0.021 | 0.004 |
| Embedding PC18 from quality | 0.006 | 0.014 | -0.000 |
| Embedding PC19 from quality | 0.008 | -0.025 | 0.008 |
| Embedding PC20 from quality | -0.003 | -0.001 | 0.000 |

#### Channel leakage · grandfather

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.285 | 0.155 | 0.114 |
| Quality from embedding · snr_db | 0.296 | 0.159 | 0.145 |
| Quality from embedding · bandwidth_hz | 0.082 | 0.154 | 0.042 |
| Quality from embedding · noise_tilt_db_per_octave | 0.019 | 0.111 | 0.017 |
| Quality from embedding · clipping_fraction | -0.004 | 0.515 | -0.005 |
| Quality from embedding · dc_offset_fs | -0.000 | 0.193 | -0.007 |
| Quality from embedding · hum_50_db | -0.015 | 0.225 | -0.004 |
| Quality from embedding · hum_60_db | -0.001 | 0.309 | 0.002 |
| Quality from embedding · modulation_ratio_db | 0.282 | 0.126 | 0.124 |
| Quality from embedding · speech_level_dbfs | 0.019 | 0.094 | 0.010 |
| Quality from embedding · log2_original_rate_khz | 0.008 | 0.528 | 0.002 |
| Embedding PC1 from quality | 0.000 | 0.117 | -0.001 |
| Embedding PC2 from quality | 0.032 | 0.080 | 0.003 |
| Embedding PC3 from quality | -0.001 | 0.075 | 0.008 |
| Embedding PC4 from quality | 0.010 | 0.032 | 0.001 |
| Embedding PC5 from quality | 0.007 | 0.004 | -0.002 |
| Embedding PC6 from quality | 0.003 | 0.020 | -0.006 |
| Embedding PC7 from quality | -0.000 | 0.001 | -0.001 |
| Embedding PC8 from quality | 0.011 | 0.092 | 0.003 |
| Embedding PC9 from quality | -0.013 | -0.008 | -0.000 |
| Embedding PC10 from quality | 0.003 | 0.038 | -0.002 |
| Embedding PC11 from quality | 0.026 | 0.014 | -0.005 |
| Embedding PC12 from quality | 0.010 | 0.006 | -0.004 |
| Embedding PC13 from quality | 0.005 | 0.007 | -0.009 |
| Embedding PC14 from quality | -0.012 | -0.003 | 0.002 |
| Embedding PC15 from quality | 0.002 | 0.015 | -0.003 |
| Embedding PC16 from quality | 0.010 | 0.042 | 0.003 |
| Embedding PC17 from quality | 0.013 | 0.020 | 0.007 |
| Embedding PC18 from quality | 0.007 | 0.021 | -0.001 |
| Embedding PC19 from quality | 0.005 | 0.008 | 0.012 |
| Embedding PC20 from quality | -0.002 | 0.004 | 0.009 |

#### Channel leakage · rainbow

| R² target | original | residual | nap |
| --- | --- | --- | --- |
| Quality from embedding · noise_floor_dbfs | 0.198 | 0.096 | 0.074 |
| Quality from embedding · snr_db | 0.218 | 0.081 | 0.097 |
| Quality from embedding · bandwidth_hz | 0.072 | 0.085 | 0.042 |
| Quality from embedding · noise_tilt_db_per_octave | 0.007 | 0.104 | 0.008 |
| Quality from embedding · clipping_fraction | -0.001 | -0.057 | -0.001 |
| Quality from embedding · dc_offset_fs | -0.008 | -0.014 | -0.013 |
| Quality from embedding · hum_50_db | -0.001 | 0.321 | 0.001 |
| Quality from embedding · hum_60_db | -0.001 | 0.272 | -0.001 |
| Quality from embedding · modulation_ratio_db | 0.133 | 0.213 | 0.024 |
| Quality from embedding · speech_level_dbfs | 0.020 | 0.022 | 0.006 |
| Quality from embedding · log2_original_rate_khz | 0.006 | 0.490 | 0.002 |
| Embedding PC1 from quality | 0.020 | 0.142 | -0.000 |
| Embedding PC2 from quality | 0.007 | 0.040 | -0.011 |
| Embedding PC3 from quality | 0.003 | 0.018 | -0.000 |
| Embedding PC4 from quality | -0.014 | -0.044 | -0.001 |
| Embedding PC5 from quality | 0.002 | 0.018 | -0.007 |
| Embedding PC6 from quality | 0.000 | 0.005 | -0.001 |
| Embedding PC7 from quality | -0.001 | 0.035 | -0.058 |
| Embedding PC8 from quality | 0.003 | 0.044 | -0.002 |
| Embedding PC9 from quality | -0.097 | -0.075 | 0.005 |
| Embedding PC10 from quality | -0.003 | 0.048 | 0.001 |
| Embedding PC11 from quality | 0.003 | 0.023 | -0.014 |
| Embedding PC12 from quality | -0.015 | -0.025 | -0.000 |
| Embedding PC13 from quality | -0.014 | -0.008 | 0.002 |
| Embedding PC14 from quality | -0.002 | -0.008 | -0.002 |
| Embedding PC15 from quality | 0.001 | 0.015 | -0.000 |
| Embedding PC16 from quality | 0.002 | 0.020 | -0.005 |
| Embedding PC17 from quality | 0.004 | 0.022 | 0.004 |
| Embedding PC18 from quality | 0.015 | 0.015 | 0.008 |
| Embedding PC19 from quality | 0.002 | -0.004 | -0.002 |
| Embedding PC20 from quality | -0.004 | -0.010 | -0.001 |


| Method | kNN-10 overlap with pc10 | kNN-10 overlap with pc10+raw | CCA canonical correlations with pc10 |
| --- | --- | --- | --- |
| original | 0.024 | 0.026 | 0.785, 0.562, 0.501, 0.450, 0.394, 0.378, 0.332, 0.212, 0.170, 0.163 |
| residual | 0.023 | 0.023 | 0.765, 0.537, 0.447, 0.372, 0.361, 0.299, 0.235, 0.192, 0.173, 0.125 |
| nap | 0.021 | 0.022 | 0.670, 0.519, 0.388, 0.342, 0.314, 0.271, 0.218, 0.198, 0.178, 0.125 |


| Acoustic comparison · held-out R² | original | residual | nap |
| --- | --- | --- | --- |
| Explorer PC1 from embedding | 0.148 | 0.147 | 0.141 |
| Explorer PC2 from embedding | 0.347 | 0.324 | 0.299 |
| Explorer PC3 from embedding | 0.311 | 0.248 | 0.282 |
| Explorer PC4 from embedding | 0.163 | 0.041 | 0.062 |
| Explorer PC5 from embedding | 0.191 | 0.139 | 0.138 |
| Explorer PC6 from embedding | 0.339 | 0.285 | 0.277 |
| Explorer PC7 from embedding | 0.200 | 0.177 | 0.196 |
| Explorer PC8 from embedding | 0.137 | 0.110 | 0.115 |
| Explorer PC9 from embedding | 0.168 | 0.086 | 0.140 |
| Explorer PC10 from embedding | 0.032 | 0.027 | 0.025 |
| Pitch, mean (Hz) from embedding | 0.441 | 0.405 | 0.435 |
| Pitch, variation from embedding | 0.253 | 0.221 | 0.214 |
| Pitch, 20th percentile (Hz) from embedding | 0.613 | 0.566 | 0.572 |
| Pitch, median (Hz) from embedding | 0.591 | 0.554 | 0.564 |
| Pitch, 80th percentile (Hz) from embedding | 0.314 | 0.301 | 0.308 |
| Pitch, 20–80 range (st) from embedding | 0.184 | 0.173 | 0.158 |
| Pitch, rising slope (st) from embedding | 0.031 | 0.029 | 0.039 |
| Pitch, rising slope variation (st) from embedding | 0.038 | 0.036 | 0.034 |
| Pitch, falling slope (st) from embedding | 0.017 | 0.016 | 0.009 |
| Pitch, falling slope variation (st) from embedding | -0.003 | 0.004 | -0.001 |
| Loudness, mean † from embedding | 0.210 | 0.112 | 0.154 |
| Loudness, variation from embedding | 0.286 | 0.090 | 0.136 |
| Loudness, 20th percentile † from embedding | 0.268 | 0.047 | 0.086 |
| Loudness, median † from embedding | 0.178 | 0.059 | 0.121 |
| Loudness, 80th percentile † from embedding | 0.235 | 0.147 | 0.176 |
| Loudness, 20–80 range † from embedding | 0.230 | 0.144 | 0.181 |
| Loudness, rising slope † from embedding | 0.141 | 0.097 | 0.126 |
| Loudness, rising slope variation † from embedding | 0.073 | 0.048 | 0.069 |
| Loudness, falling slope † from embedding | 0.169 | 0.111 | 0.145 |
| Loudness, falling slope variation † from embedding | 0.082 | 0.059 | 0.065 |
| Spectral flux, mean from embedding | 0.173 | 0.105 | 0.128 |
| Spectral flux, variation from embedding | 0.186 | 0.073 | 0.092 |
| MFCC 1, mean from embedding | 0.051 | 0.065 | 0.047 |
| MFCC 1, variation from embedding | 0.057 | 0.022 | 0.044 |
| MFCC 2, mean from embedding | 0.156 | 0.133 | 0.163 |
| MFCC 2, variation from embedding | -0.001 | -0.001 | -0.001 |
| MFCC 3, mean from embedding | 0.186 | 0.170 | 0.173 |
| MFCC 3, variation from embedding | 0.009 | 0.009 | 0.012 |
| MFCC 4, mean from embedding | 0.296 | 0.271 | 0.275 |
| MFCC 4, variation from embedding | -0.001 | -0.015 | -0.002 |
| Jitter, mean from embedding | 0.022 | 0.024 | 0.016 |
| Jitter, variation from embedding | 0.031 | 0.035 | 0.033 |
| Shimmer, mean (dB) from embedding | 0.118 | 0.111 | 0.104 |
| Shimmer, variation from embedding | 0.082 | 0.086 | 0.081 |
| Harmonics-to-noise, mean (dB) from embedding | 0.362 | 0.343 | 0.323 |
| Harmonics-to-noise, variation from embedding | 0.143 | 0.089 | 0.124 |
| H1–H2, mean (dB) from embedding | 0.232 | 0.205 | 0.220 |
| H1–H2, variation from embedding | 0.004 | 0.001 | 0.003 |
| H1–A3, mean (dB) from embedding | 0.209 | 0.197 | 0.202 |
| H1–A3, variation from embedding | 0.178 | 0.090 | 0.169 |
| F1, mean (Hz) from embedding | 0.161 | 0.144 | 0.158 |
| F1, variation from embedding | 0.223 | 0.201 | 0.196 |
| F1 bandwidth, mean (Hz) from embedding | 0.035 | 0.031 | 0.040 |
| F1 bandwidth, variation from embedding | 0.048 | 0.058 | 0.060 |
| F1 level re F0, mean (dB) from embedding | 0.202 | 0.138 | 0.176 |
| F1 level re F0, variation from embedding | 0.208 | 0.146 | 0.188 |
| F2, mean (Hz) from embedding | 0.219 | 0.173 | 0.193 |
| F2, variation from embedding | 0.217 | 0.192 | 0.191 |
| F2 bandwidth, mean (Hz) from embedding | 0.073 | 0.094 | 0.066 |
| F2 bandwidth, variation from embedding | 0.133 | 0.147 | 0.136 |
| F2 level re F0, mean (dB) from embedding | 0.298 | 0.226 | 0.252 |
| F2 level re F0, variation from embedding | 0.298 | 0.226 | 0.266 |
| F3, mean (Hz) from embedding | 0.204 | 0.180 | 0.209 |
| F3, variation from embedding | 0.238 | 0.181 | 0.219 |
| F3 bandwidth, mean (Hz) from embedding | 0.122 | 0.083 | 0.123 |
| F3 bandwidth, variation from embedding | 0.299 | 0.276 | 0.281 |
| F3 level re F0, mean (dB) from embedding | 0.309 | 0.225 | 0.263 |
| F3 level re F0, variation from embedding | 0.325 | 0.251 | 0.278 |
| Alpha ratio, voiced, mean (dB) from embedding | 0.187 | 0.165 | 0.169 |
| Alpha ratio, voiced, variation from embedding | 0.067 | 0.042 | 0.056 |
| Hammarberg index, voiced, mean from embedding | 0.183 | 0.184 | 0.154 |
| Hammarberg index, voiced, variation from embedding | 0.071 | 0.046 | 0.080 |
| Slope 0–500 Hz, voiced, mean from embedding | 0.203 | 0.168 | 0.166 |
| Slope 0–500 Hz, voiced, variation from embedding | 0.156 | 0.098 | 0.113 |
| Slope 500–1500 Hz, voiced, mean from embedding | 0.036 | 0.047 | 0.040 |
| Slope 500–1500 Hz, voiced, variation from embedding | 0.034 | 0.022 | 0.045 |
| Spectral flux, voiced, mean from embedding | 0.135 | 0.124 | 0.126 |
| Spectral flux, voiced, variation from embedding | 0.026 | 0.042 | 0.024 |
| MFCC 1, voiced, mean from embedding | 0.132 | 0.124 | 0.105 |
| MFCC 1, voiced, variation from embedding | 0.053 | 0.034 | 0.062 |
| MFCC 2, voiced, mean from embedding | 0.259 | 0.233 | 0.254 |
| MFCC 2, voiced, variation from embedding | 0.000 | 0.000 | -0.000 |
| MFCC 3, voiced, mean from embedding | 0.259 | 0.240 | 0.247 |
| MFCC 3, voiced, variation from embedding | 0.001 | 0.000 | 0.004 |
| MFCC 4, voiced, mean from embedding | 0.374 | 0.358 | 0.362 |
| MFCC 4, voiced, variation from embedding | -0.004 | 0.010 | 0.006 |
| Alpha ratio, unvoiced, mean (dB) from embedding | 0.059 | 0.081 | 0.068 |
| Hammarberg index, unvoiced, mean from embedding | -0.019 | 0.006 | 0.011 |
| Slope 0–500 Hz, unvoiced, mean from embedding | 0.179 | 0.085 | 0.128 |
| Slope 500–1500 Hz, unvoiced, mean from embedding | 0.108 | 0.065 | 0.047 |
| Spectral flux, unvoiced, mean from embedding | 0.109 | 0.070 | 0.064 |
| Loudness peaks per second from embedding | 0.311 | 0.055 | 0.110 |
| Voiced segments per second from embedding | 0.187 | -0.004 | 0.065 |
| Voiced segment length, mean (s) from embedding | 0.239 | 0.138 | 0.141 |
| Voiced segment length, SD (s) from embedding | 0.176 | 0.072 | 0.088 |
| Unvoiced segment length, mean (s) from embedding | 0.249 | 0.079 | 0.140 |
| Unvoiced segment length, SD (s) from embedding | 0.165 | 0.024 | 0.070 |
| Equivalent sound level (dB) † from embedding | 0.098 | 0.072 | 0.070 |
| Embedding PC1 from pc10+raw | 0.477 | 0.340 | 0.227 |
| Embedding PC2 from pc10+raw | 0.181 | 0.099 | 0.132 |
| Embedding PC3 from pc10+raw | 0.017 | 0.042 | 0.229 |
| Embedding PC4 from pc10+raw | 0.108 | 0.086 | 0.309 |
| Embedding PC5 from pc10+raw | 0.311 | 0.253 | 0.174 |
| Embedding PC6 from pc10+raw | 0.363 | 0.331 | 0.196 |
| Embedding PC7 from pc10+raw | 0.134 | 0.122 | 0.134 |
| Embedding PC8 from pc10+raw | 0.189 | 0.166 | 0.106 |
| Embedding PC9 from pc10+raw | 0.171 | 0.169 | 0.086 |
| Embedding PC10 from pc10+raw | 0.079 | 0.082 | 0.062 |
| Embedding PC11 from pc10+raw | 0.069 | 0.019 | 0.042 |
| Embedding PC12 from pc10+raw | 0.057 | 0.039 | 0.032 |
| Embedding PC13 from pc10+raw | 0.044 | 0.051 | 0.028 |
| Embedding PC14 from pc10+raw | 0.014 | 0.003 | 0.042 |
| Embedding PC15 from pc10+raw | 0.048 | 0.041 | 0.060 |
| Embedding PC16 from pc10+raw | 0.037 | 0.029 | 0.015 |
| Embedding PC17 from pc10+raw | 0.016 | 0.009 | 0.020 |
| Embedding PC18 from pc10+raw | 0.043 | 0.027 | 0.023 |
| Embedding PC19 from pc10+raw | 0.051 | 0.006 | 0.016 |
| Embedding PC20 from pc10+raw | 0.005 | -0.001 | 0.026 |
