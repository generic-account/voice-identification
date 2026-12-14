# Active preference learning for voice selection: literature review

Scope: pairwise "which voice would you rather use" choices over ~857 CLAC female speakers, each described by 88 eGeMAPS features and ~10 PCs, with a budget of 100–400 comparisons. Written to set the parameters for a simulated-listener benchmark and to shortlist algorithms.

Labels: **[evidence]** means the claim is taken from the cited source. **[extrapolation]** means it is our inference from that source. **[thin]** means few or only indirect studies exist.

---

## Summary of recommendations

1. **Use a feature-based model. Per-item models cannot work here.** With T = 100–400 comparisons and n = 857 items, most voices are never heard. Per-item rankers (TrueSkill/ASAP, sorting, classic dueling bandits) need several comparisons per item ([Mikhailiuk et al. 2021](https://arxiv.org/abs/2004.05691) count budgets in multiples of n(n−1)/2). The model has to share strength through features.
2. **Main model: a Gaussian-process (GP) preference model over the PCs.** Use a probit likelihood, a composite kernel (ARD Matérn + linear + per-item nugget), and an explicit lapse term. A fixed ideal-point or quadratic model is the rigid shape the user is worried about. It should be a baseline, not the product.
3. **Hedge the acquisition.** Mix landscape-learning queries (BALD) with top-finding queries (Thompson/dueling-TS or EUBO). Add 10–20% random or space-filling pairs. Active learning can do *worse than random* under misspecification, noise, or drift ([Keswani et al. 2024](https://arxiv.org/abs/2407.18889)).
4. **Expect noisy listeners.** The literature implies that for random pairs a listener agrees with their own stable preference only about 75–90% of the time. For the near-tie pairs an active learner picks, agreement is lower. Taste is mostly private: for adult-directed speech only about 25% of stable variance is shared ([Bruder et al. 2024](https://doi.org/10.1098/rsos.241623)). A population prior therefore helps only a little.
5. **Benchmark across 9 utility families**, several of them deliberately outside the GP/ideal-point model class (off-PCA features, item-idiosyncratic residuals, multimodal, oblique ridges). Use 3–4 noise levels, lapses, position bias, and drift. Report results per family plus the worst case.
6. **Metrics:** top-k recall, normalized simple regret, Spearman/Kendall over all items, *mode coverage* for multimodal listeners, held-out choice log-loss and calibration, and per-query latency.

---

## 1. Shape of voice-preference functions

### Pitch (F0): mostly directional for female voices judged by men, with no clear peak in the natural range
- In a correlational study, men's attractiveness ratings of women's voices rose *linearly* with F0. When F0 was manipulated at low, average and high starting points, the raised versions won every time. Men preferred higher-than-average pitch, which contradicts a simple averageness account ([Feinberg, DeBruine, Jones & Perrett 2008, *Perception* 37:615](https://experts.mcmaster.ca/display/publication299054)). **[evidence]**
- In a 2AFC constant-stimuli study, female voices were manipulated from 160 to 300 Hz in 2 Hz steps around a 211 Hz average voice. Men preferred the higher pitch across the *entire* range, with no peak or reversal up to 300 Hz. The JND for attractiveness (the 75% point) was **18.2% of F0 (SD 8.6%)**, against 4.1% for pure pitch discrimination ([Re, O'Connor, Bennett & Feinberg 2012, PLoS ONE](https://doi.org/10.1371/journal.pone.0032719)). **[evidence]** The sample was small: 19 students.
  - *Implication* **[extrapolation]:** natural female F0 spread is roughly ±10% per SD. A 1-SD pitch difference therefore moves choice probability only to about 0.6–0.65. Pitch-driven preferences are real but *shallow* relative to choice noise.
- In contrast, low-pitched female voices are heard as more dominant (Borkowska & Pawlowski 2011, *Anim Behav*), and some studies find low female pitch "sexy" or find no effect. Context matters, per the review in [PMC6304053](https://pmc.ncbi.nlm.nih.gov/articles/PMC6304053). **[thin: secondary source]**
- Caveat: all of this is *heterosexual mate-attractiveness* research. Choosing a voice "to use in conversation" (for oneself or an assistant) is a different task. No study we found estimates that preference function directly. **[thin]**

### Formants / apparent vocal-tract length, breathiness, spectral tilt
- Men preferred female voices that signal a smaller body: **higher F0, wider formant spacing, and breathier voice**. This came from resynthesis of natural and synthetic sentences ([Xu, Lee, Wu, Liu & Birkholz 2013, PLoS ONE](https://doi.org/10.1371/journal.pone.0062397)). Breathiness raised attractiveness for *both* sexes. **[evidence]**
- Attractiveness was predicted by a *constellation* of features: apparent talker size, plus conformity to community speech norms (vowel space, voice quality). PCA of vowel and voice-quality measures was entered into regressions; 30 + 30 voices, isolated words ([Babel, McGuire & King 2014, PLoS ONE](https://doi.org/10.1371/journal.pone.0088616)). The "norm conformity" component implies a *stabilizing* (ideal-point) element on some dimensions, sitting alongside directional ones. **[evidence/extrapolation]**
- Pisanski & Rendall (2011, JASA) found formants weighted more heavily than F0 for male voices, with "more mixed" results for female voices. **[thin: we saw this only as cited by later reviews]**

### Averageness: contested
- Morphing 2–32 voices together raised attractiveness, which was attributed partly to higher HNR and smoother texture ([Bruckert et al. 2010, *Curr Biol*](https://research.bangor.ac.uk/portal/en/researchoutputs/vocal-attractiveness-increases-by-averaging(b250b9d2-7cb7-4931-9adc-1685bab05183).html)).
- A direct replication found **no effect of averaging** ([Ostrega, Feinberg, Jones et al. 2024, *Sci Rep*](https://doi.org/10.1038/s41598-024-61064-9)).
- In naturalistic sentences, attractiveness correlated strongly and *negatively* with deviation-based distinctiveness ([Zäske, Skuk & Schweinberger 2020, RSOS](https://doi.org/10.1098/rsos.201244)).
- **Net:** a "centre-of-distribution" ideal point is plausible for *some* listeners or dimensions. It is not a universal law. Averaging also confounds averageness with voice-quality cleanness (HNR), which may map onto our spectral-tilt and recording-quality PC. **[extrapolation]**

### Pitch × formant interactions and perceived femininity
- In a meta-analysis, speaking F0 explained **41.6%** of the variance in perceived speaker gender ([Leung, Oates & Chan 2018, JSLHR](https://doi.org/10.1044/2017_JSLHR-S-17-0067)). Later work found formant contributions "substantially larger relative to F0 than previously reported" ([Leung et al. 2021, JSLHR](https://doi.org/10.1044/2021_JSLHR-20-00747)).
- Shifting F0 and formants *together* changes gender perception more than either cue alone ([Hillenbrand & Clark 2009](https://doi.org/10.3758/app.71.5.1150), as summarized in later JSLHR work). F0 and vocal-tract resonance have comparable impact ([Skuk & Schweinberger 2014, JSLHR](https://doi.org/10.1044/1092-4388(2013/12-0314))). **[evidence]**
- *Implication:* femininity is roughly an **oblique composite** of pitch and resonance. This matches our "pitch + F1/F2/F3" PC, but a listener's target may lie on a combination the PCA does not align with. Cue *congruence* (high F0 with short vocal tract) may matter, which is an interaction term. **[extrapolation]**

### Transgender voice goals **[thin]**
- No quantitative study of target-voice *selection* was found. Qualitative HCI and SLP work reports that goals are **individual, multi-faceted, and shift during training**, and that rigid "industry-standard" binary targets demotivate trainees. Ten trainees and six experts were interviewed ([Povinelli, Zhu & Zhao 2025, CHI; arXiv 2410.09958](https://arxiv.org/abs/2410.09958)). See also client-goal studies in [JSLHR 2023](https://pubs.asha.org/doi/abs/10.1044/2023_JSLHR-23-00258) and [AJSLP 2025](https://pubs.asha.org/doi/10.1044/2025_AJSLP-24-00369).
- *Implication* **[extrapolation]:** plateau or threshold shapes ("feminine enough, then other things matter") and drifting goals are realistic and should be simulated. This pool contains only cis women, so "femininity" varies only within the female range.

### Individual differences: shared vs private taste
| Domain | Finding | Source |
|---|---|---|
| Faces | Retest reliability **.74**, mean inter-judge r **.40**, beholder index bi1 = **.49** (private ≈ shared) | [Hönekopp 2006, JEP:HPP](https://doi.org/10.1037/0096-1523.32.2.199) |
| Faces (twins) | About 50% agreement and 50% disagreement with others; idiosyncratic part driven by unique environment, not genes | [Germine et al. 2015, *Curr Biol*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4629915) |
| **Speaking voices (adult-directed)** | Private share of stable variance bi1 = **.75** (bi2 = .90); MM1 agreement .36; Krippendorff α low (.16 overall) | [Bruder, Frieler & Larrouy-Maestri 2024, RSOS](https://doi.org/10.1098/rsos.241623) |
| Infant-directed speech / singing styles | bi1 = .59–.74 | same |
| Voice trait impressions | Idiosyncratic ≈ shared for inferred traits (trustworthiness); shared dominates for gender and age; voice impressions less consistent than face impressions | [Lavan & Sutherland 2024, *Cognition*](https://doi.org/10.1016/j.cognition.2024.105881) |
| Singing | Perceptual ratings, *not acoustic features*, predict liking | [Bruder et al. 2024, *Sci Rep*](https://doi.org/10.1038/s41598-024-58924-9) |

Both Hönekopp and Bruder warn that Cronbach's α (≈ .90–.95 in these data) hugely overstates agreement. **Takeaways:**
- About 25–50% of a listener's stable voice preference is shared with others.
- A non-trivial part is probably *not captured by acoustic features at all*.
- Per-listener learning is essential, and the model needs an item-level residual term.

---

## 2. Noise in pairwise preference choices

| Quantity | Value | Source / derivation |
|---|---|---|
| Retest reliability of attractiveness ratings | .74 (faces, 1-week interval) | Hönekopp 2006 **[evidence]** |
| Voice-liking retest | About half of online raters reach r ≥ .5 | Bruder et al. 2024, citing earlier work **[evidence]** |
| Implied agreement with own stable preference, random pairs | ≈ **0.75** (ρ = .5) to **0.83** (ρ = .74) to **0.90** (ρ = .9), using P = ½ + arctan(√(ρ/(1−ρ)))/π under Gaussian noise | **[extrapolation]** |
| Same-pair switching on repeated binary choice | "Not uncommon to find **15–30%**" (risky choice) | [Loomes et al. working paper](https://text.www2.warwick.ac.uk/fac/soc/economics/staff/academic/loomes/workingpapers/modelsofni1002final.pdf), citing [Hey & Orme 1994](https://doi.org/10.2307/2951749) and Camerer 1989 **[evidence; different domain]** |
| Inter-annotator agreement on subjective pairwise preferences | 72.6 ± 1.5% (training labelers), 77.3 ± 1.3% (held-out) | [Ouyang et al. 2022](https://arxiv.org/abs/2203.02155) **[evidence; text domain]** |
| Lapse rate (stimulus-independent errors) | Typically a few percent. Psychophysics fits often bound λ at ≤ ~6%. Ignoring lapses biases slope estimates | [Wichmann & Hill 2001](https://doi.org/10.3758/BF03194544); disputed by [Prins 2012](https://home.olemiss.edu/~nprins/Research.html) **[evidence; exact bound not verified in full text]** |
| Psychometric scale | 1 JND = 75% preference (Thurstone Case V, σ conventions) | [Pérez-Ortiz & Mantiuk 2017](https://arxiv.org/abs/1712.03686) |
| Order / position effects, audio | Time-order errors in auditory *preference* are real. They can be positive or negative depending on ISI (1.5 s positive, ≥ 2 s negative) and on valence: with two liked items the first is favored, with two disliked items the second (Koh 1967; Beebe-Center; [Englund & Hellström](https://psychologie.lw.uni-leipzig.de/fechner/generalinfo/PDFs/AHellstrom.pdf)). In TTS evaluation, testing pairs in only one order can change rankings ([Janska et al. 2012](https://www.cstr.ed.ac.uk/downloads/publications/2012/janskaeral_IS_2012.pdf)). Sequential tasting shows a strong first-option advantage ([Mantonakis et al. 2009](https://pubmed.ncbi.nlm.nih.gov/19843263)) | **[thin: no clean human A/B percentage found]**. LLM audio judges show 10–15 pp order asymmetries (not human) |
| Fatigue | ITU-R BS.562 advises sessions of ≤ 15–20 min without a break ([ITU-R BS.562-3](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.562-3-199006-W!!PDF-E.pdf)). Crowdsourced preference tests show inattentive or "cheating" responders that increase over time if unchecked | **[evidence; no drift-rate numbers]** |
| Attractiveness JND for F0 (female voices, men rating) | 18% of F0 for the 75% point | Re et al. 2012 |

**Session arithmetic [extrapolation]:** 2 × ~3 s clips plus decision time is about 8–10 s per comparison. 400 comparisons is therefore about 55–65 min, which spans several ITU-length sessions. Drift *between sessions* is likely, and so are context/range effects.

**Active selection raises the effective error rate.** Uncertainty-seeking methods pick near-ties, where P(choice) ≈ 0.5–0.7. For those pairs the *observed* inconsistency can be 30–45% even when the listener is reliable. **[extrapolation]**

---

## 3. Active preference-learning algorithms

Notation: n = 857 items, T ≤ 400, d ≈ 10 features. A GP posterior over all n items as one joint Gaussian needs 734k doubles (≈ 6 MB). A Cholesky factorization of n × n is ≈ 2 × 10⁸ flops, roughly 0.1–0.5 s in plain JS or WASM. Scoring *all* 367k pairs given μ and Σ costs O(1) per pair. **Exhaustive pair search is feasible in a browser** (run it in a Web Worker during playback).

| Method | Optimizes | Failure modes | Cost at n≈850 | How it was evaluated |
|---|---|---|---|---|
| **GP preference learning**: probit, Laplace/EP ([Chu & Ghahramani 2005](https://doi.org/10.1145/1102351.1102369)) | Whole latent utility surface | Laplace/Gaussian posteriors ignore the true *skewness* and give inaccurate duel probabilities ([Benavoli, Azzimonti & Piga 2021](https://arxiv.org/abs/2008.06677); [Takeno et al. 2023, ICML](https://arxiv.org/abs/2302.01513)). Hyperparameters are overconfident with little data. Stationary kernels miss off-feature taste | Newton/EP O(n³) or O(T³ + nT²) per update | Benchmark datasets; synthetic functions |
| **BALD** for preferences ([Houlsby et al. 2011](https://arxiv.org/abs/1112.5745); collaborative version [Houlsby et al. 2012](https://proceedings.nips.cc/paper_files/paper/2012/file/afdec7005cc9f14302cd0474fd0f3c96-Paper.pdf)) | Information about the *model* (landscape) | Chases near-ties, which are frustrating for users. Under lapses it chases noise. Ignores the top. Myopic | Closed form per pair: h(Φ(μ/√(σ²+1))) − C/√(σ²+C²)·exp(−μ²/2(σ²+C²)), C = √(π ln2/2) | Classification and preference benchmarks |
| **PBO**: Copeland/dueling-TS ([González et al. 2017, ICML](https://arxiv.org/abs/1704.03651)); EI for preferences ([Brochu et al. 2007](https://papers.nips.cc/paper/3219-active-preference-learning-with-discrete-choice-data)) | Find the best (Condorcet/Copeland winner) | Soft-Copeland integration is expensive. Exploitation | Moderate | 1–2D test functions (Forrester, six-hump camel, …) **[from memory]** |
| **EUBO / qEUBO** ([Lin et al. 2022](https://arxiv.org/abs/2203.11382); [Astudillo et al. 2023](https://arxiv.org/abs/2303.15746)) | E[max utility of shown items] → *top item* | One-step Bayes-optimal only without noise; with noise it is within an additive constant. Concentrates on the current best region (mode collapse) and can neglect secondary modes. qEI can fail to converge | Closed form for q = 2 (Clark): μᵢΦ(δ/θ) + μⱼΦ(−δ/θ) + θφ(δ/θ). Trivial over 367k pairs | Ackley6, Alpine1-7, Hartmann6, CarCab7, Sushi4, Animation5. Logistic noise tuned to 10/20/30% error on top-1% pairs. 150 queries. Metric: log simple regret |
| **Dueling bandits**: SelfSparring/kernel TS ([Sui et al. 2017, UAI](https://arxiv.org/abs/1705.00253)); DTS ([Wu & Liu 2016](https://arxiv.org/abs/1604.07101)); survey ([Bengs et al. 2021, JMLR](https://arxiv.org/abs/1807.11398)); MaxMinLCB ([Pásztor, Kassraie & Krause 2024, NeurIPS](https://arxiv.org/abs/2406.16745)) | Cumulative regret, i.e. show good items while learning | Item-wise versions are hopeless at T < n. Regret focus gives poor landscape coverage. TS explores modes only in proportion to P(best) | GP-TS: one posterior draw per arm per query (Cholesky or Matheron update) | Synthetic and kernelized benchmarks; regret |
| **Active ranking / scaling**: ASAP ([Mikhailiuk et al. 2021](https://arxiv.org/abs/2004.05691)); sorting ([Maystre & Grossglauser 2017](https://arxiv.org/abs/1502.05556)); embedding ranking ([Jamieson & Nowak 2011, NeurIPS](https://papers.nips.cc/paper/4427-active-ranking-using-pairwise-comparisons)) | Full ranking / scale | No features means it needs several standard trials of n(n−1)/2 comparisons. Sorting is poor on RMSE. Unbalanced designs degrade results (ASAP uses MST batches) | ASAP: O(n²) EIG per step | 20 conditions, Thurstone β = 1, score ranges [0,1], [0,5], [0,20]. RMSE and SROCC |
| **Contextual ordering, GURO/BayesGURO** ([Bergström et al. 2024, NeurIPS](https://arxiv.org/abs/2405.03059)) | Ordering error, in- and out-of-sample | Linear-logistic model can be misspecified; their *hybrid* adds per-item parameters | O(n²) per step (subsample pairs) | 4 tasks, 3 with human comparisons |
| **Ideal-point InfoGain / MCMV** ([Canal et al. 2019, ICML](https://arxiv.org/abs/1905.04363); [Massimino & Davenport 2021, JMLR](https://jmlr.org/papers/v22/18-105.html)) | Localize one ideal point | **Exactly the rigid-shape risk**: unimodal, Euclidean. Robust to logistic-vs-Gaussian noise mismatch | Cheap (sampling posterior) | Yummly Food-10k embedding, simulated users |
| **Diversity BO**, ROBOT ([Maus et al. 2023, AISTATS](https://arxiv.org/abs/2210.10953)) | Set of good *and* diverse solutions | Not preferential. Needs a diversity metric | Adds little | Molecules and other structured domains |

Prior voice-specific work is sparse. Human-in-the-loop searches of speaker-embedding space exist ([arXiv 2206.10256](https://arxiv.org/abs/2206.10256), sequential line search plus BO; [arXiv 2408.17068](https://arxiv.org/abs/2408.17068)), but neither benchmarks pairwise-preference acquisition functions. **[thin]**

**Top-finding vs landscape:**
- EUBO, PBO and dueling bandits target the maximum.
- BALD, ASAP and GURO target the whole surface.
- Thompson sampling sits in between.
- None of them explicitly targets *multiple liked regions*. That has to come from the model, a mixed acquisition, or a diversified final recommendation.

---

## 4. Simulated users in the literature, and protocol

- **Utility families used so far:**
  - Standard BO test functions: Ackley, Hartmann, Alpine, Levy, Forrester.
  - Real-preference-derived surfaces: Sushi from Kamishima 2003, Animation, CarCab (Astudillo 2023).
  - Uniform-random latent scores at varying spread (ASAP).
  - Ideal points in an embedding (Canal 2019).
  - Logistic/linear models (GURO).
- **Noise models:** Thurstone/probit or Bradley–Terry/logistic. The noise scale is set either by a fixed β or by a **target error rate on near-optimal pairs** (qEUBO: 10/20/30%). Canal 2019 tests *mismatched* noise (Gaussian responses, logistic model).
- **Metrics:** log simple regret (qEUBO), RMSE and SROCC (ASAP), cumulative regret (bandits), ordering error (GURO), and estimation error of the ideal point (Canal).
- **Known protocol problems** **[extrapolation from Keswani 2024 and the misspecified-GP-bandit literature]:**
  - Benchmarks drawn from the model's own prior (GP samples, ideal points) flatter that model.
  - Low-dimensional smooth test functions flatter stationary kernels.
  - Noise-free or fixed-noise settings flatter information-greedy methods.
  - **Remedies:** generate utilities from families outside every candidate's model class; tie the noise scale to an interpretable error rate; include drift and lapses; always report against random selection; fix the family and parameter grid *before* tuning algorithms; report the per-family worst case as well as the mean.

---

## 5. Proposed synthetic-listener families

Let x be an item's standardized feature vector. Standardize every u to SD 1 over the 857 items, *then* add noise. Define half of the utilities on **raw eGeMAPS features or residual PCs (11+)** so that the 10-PC model is misspecified.

| # | Family | Definition (sketch) | Parameters | Justification |
|---|---|---|---|---|
| F1 | Monotone linear | u = w·x; w sparse (1–3 PCs) or a dense random direction | | Feinberg 2008; Re 2012 (directional F0) |
| F2 | Saturating / threshold | u = Σ aₖ·sigmoid((xₖ − cₖ)/sₖ) | cₖ at the 30–70th percentile; sₖ 0.1–0.5 SD | "Feminine enough" goals (Povinelli 2025) |
| F3 | Single ideal point | Anisotropic Gaussian bump at a random item (not the centroid), or at the centroid ("averageness") | 1–4 relevant dims; width 0.5–2 SD | Babel 2014 norm conformity; Zäske 2020; Bruckert 2010 (contested) |
| F4 | Multimodal | Mixture of 2–4 bumps ≥ 2 SD apart | Heights 1 and 0.5–0.9; widths 0.3–1 SD | The user's concern; private taste |
| F5 | Oblique ridge | u = g(v·x) − β‖(I − vvᵀ)(x − c)‖², v a random non-axis direction (e.g. F0 + formants) | | Femininity composite (Leung 2021; Hillenbrand & Clark 2009) |
| F6 | Interaction / congruence | u = xₐ·x_b (saddle), or "high pitch only if breathy/low tilt" | | Xu 2013 body-size congruence |
| F7 | Off-feature | Utility on raw features absent from or diluted in the top PCs (HNR/jitter roughness, speech rate, a specific formant) | 20–50% of variance off-PC | Truncated PCA; recording-quality confounds |
| F8 | Item-idiosyncratic | u = f(x) + εᵢ, εᵢ ~ N(0, τ²) | τ² = 10–50% of variance | Acoustics poorly predict liking (Bruder 2024 *Sci Rep*) |
| F9 | Shared + private | u = √α·s(x) + √(1−α)·p(x), with s common across simulated users | α ∈ {0.25, 0.5} | bi1 = .75 for speech (Bruder 2024); .49 for faces (Hönekopp 2006) |

**Response model.** P(choose A) = λ/2 + (1 − λ)·Φ((u_A − u_B + b·o)/σ_ε), where o = ±1 encodes presentation order.

| Parameter | Grid | Notes |
|---|---|---|
| Signal/noise, set by random-pair agreement P_rand = ½ + arctan(√2·σ_u/σ_ε)/π | σ_u/σ_ε ∈ {0.5, 0.7, 1.4, 2.1}, giving P_rand ≈ .70, .75, .85, .90 | From retest .5–.9 and 15–30% switching |
| Link misspecification | Also test logistic and Student-t links | Canal 2019 mismatch test |
| Lapse λ | {0, 0.03, 0.08}, plus 0.15 as a stress test | Wichmann & Hill; crowdsourced inattention |
| Position bias b | Shift P(first) at a tie by {0, ±5, ±10} pp (b ≈ 0.13σ_ε, 0.25σ_ε). Optional valence-dependent sign: favor first if both liked, second if both disliked | Koh 1967; Englund & Hellström **[thin]** |
| Drift | Random walk on weights/centres, total SD {0, 0.15, 0.3}·σ_u over the session. Optional jump at session boundaries every ~100 trials | Changing goals (Povinelli 2025); session length |
| Fatigue | σ_ε grows linearly to {1.0, 1.5}× by trial 400; λ grows to 2× | ITU session limits **[extrapolation]** |

---

## 6. Ranked algorithm shortlist

All candidates share one inference core:
- probit GP over all 857 items;
- kernel = ARD Matérn-5/2 on the 10 PCs + linear kernel + item nugget (τ²), with a learned lapse;
- hyperparameters by a small grid with Bayesian model averaging (BMA), refit every ~10 trials;
- EP preferred over Laplace, or Laplace with a calibration check.

1. **GP + hybrid acquisition (recommended default).**
   - Schedule: BALD-weighted for the first ~30–50 trials; then alternate GP-Thompson pairs (two independent posterior draws, argmax of each, second draw resampled if the same item comes up) with qEUBO pairs; ε = 10–20% random or space-filling pairs throughout.
   - Final output: a *diversified* top list, i.e. greedy over posterior mean with a minimum PC-space distance, or local maxima of μ on a kNN graph of items.
   - Cost: well under 1 s per query.
   - Pitfalls: kernel hyperparameter collapse early on; Laplace skew.
2. **GP + pure Thompson / SelfSparring** (Sui 2017).
   - Simple, naturally multimodal in proportion to P(best), and it shows good items, which is good UX.
   - Pitfall: under-explores clearly-secondary modes and spends little on the landscape.
3. **GP + qEUBO (q = 2)** (Astudillo 2023).
   - Strongest evidence for top-item regret.
   - Pitfall: mode collapse and an optimistic view of noise. Include it to quantify the top-vs-coverage trade-off.
4. **GP + BALD only** (Houlsby 2011).
   - Best expected for all-item rank correlation.
   - Pitfalls: frustrating near-tie pairs; hurt by lapses.
5. **Bayesian logistic/BT on expanded features** (linear + quadratic + pairwise interactions + per-item hybrid terms) with BayesGURO or InfoGain (Bergström 2024).
   - Cheap and strong parametric baseline. It generalizes the ideal point.
   - Pitfall: misses F4/F7 shapes.
6. **Baselines:** uniform random pairs, and the ideal-point InfoGain model (Canal 2019), which represents the "rigid shape" the user fears. Optionally add ASAP item-only scaling to show why features are needed.

Hedging variants worth one sweep each:
- a random-Fourier-feature (~500 features) Bayesian linear model as a GP surrogate;
- a deep or neural-ensemble utility, since [Wang, Branke & Poloczek 2025](https://arxiv.org/abs/2501.18792) find ensembles competitive in BOPE.

---

## 7. Evaluation metrics

Report each metric at T = 25, 50, 100, 200, 400, with ≥ 50 seeds per cell.

1. **Top-k recall** (k = 10, 25, 50): overlap of the predicted top-k with the true top-k.
2. **Normalized simple regret:** true-utility percentile, or (u* − u(argmax μ))/σ_u, of the single recommended voice and of the best of the top 5 shown.
3. **Rank agreement over all 857 items:** Spearman ρ, Kendall τ, and top-weighted Kendall or NDCG.
4. **Mode coverage** (F4 and F9): fraction of true modes with ≥ 1 diversified top-10 item inside that mode's top-q% basin. Also *secondary-mode recall*.
5. **Held-out choice prediction:** log-loss and Brier score on fresh simulated pairs, both random pairs and top-decile pairs. Calibration (ECE) to detect Laplace overconfidence.
6. **Robustness summary:** per-family mean, worst-family score, and mean rank across families. Always report *relative to random selection*.
7. **UX proxies:** share of shown pairs with |Δu| < 0.2σ_u (frustrating near-ties); number of distinct voices heard; mean true utility of shown items (exposure regret).
8. **Cost:** median and p95 ms per update and selection, measured in the browser at n = 857, T = 400.
