# Handoff: voice-identification

Handed off 2026-12-13 from the owner's laptop to agent-hub. Branch `listener-prototype` holds all
current work; `main` is only the first commit. Read this file, then `AGENTS.md`.

## Goal

A personal website that A/B tests **female voices** so the owner, a trans woman looking for a voice
reference, can find which voices she prefers to *use in conversation*. It does not generate
voices: it uses real recordings of American English female speakers from MIT's CLAC corpus. The
longer-term aim is an adaptive search that learns her preferences across the whole voice space in
as few comparisons as possible. It should find every area of the space she likes, without pushing
her along one or two axes.

### How a comparison works
- **Pairing.** Two different voices read **the same sentence** of the same passage: the Grandfather
  Passage or the Rainbow Passage. The prompt is shown above two boxes, Voice A and Voice B, and the
  question is "Which voice would you rather use in conversation?"
- **Answers.** Choose A, Choose B, Both, Neither, or Skip.
  - **Outside target accent** hides a voice from future pairs. It is stored separately and can be
    restored.
  - **☆ Star** saves a voice to a Starred list. Stars are for saving and sharing only. The owner
    decided they must **never** affect scoring.
- **Pair scheduler.** Since 2026-12-14 the page asks a GP preference model in a module Worker
  for the next voice pair (`web/gp-listener.mjs`, `LISTENER_STRATEGY`; see "Adaptive search" below)
  and maps it to two clips of the same sentence. `web/pairs.mjs` is the fallback when the worker
  or `explorer.json` is unavailable. The fallback, `nextPair`, is a deterministic coverage
  scheduler, seeded per session.
  - It gives priority to voices with the fewest exposures and avoids voice pairs already compared.
  - It never repeats a clip pair, and breaks ties with an FNV-style hash.
  - The "mixed" playlist alternates the two passages.
  - With the same catalog, votes and seed, a session resumes at the same pair.
  - It does not use the ranking or the voice features.
- **Ranking** (`web/preferences.mjs`): by the GP posterior mean when the worker is running
  (`rankPosterior`); otherwise `rankVoices`, a regularized Bradley–Terry model, logistic, with an L2
  pull to 0, fitted by gradient steps in the browser.
  - Only A/B choices count. Both, Neither and Skip are stored but ignored.
  - The page shows the Highest-ranked and Lowest-ranked lists (up to 10 each, with win–loss records).
  - **Copy link** builds `#shortlist=<top 10 ids>&starred=<ids>`. That link opens a listen-only
    shortlist view; it carries voice IDs only, never votes.
- **Voice explorer** (`web/explorer.mjs`, `web/scatter.mjs`): a square canvas scatter of all 857
  voices.
  - Axes are switchable between 10 PCA components and 88 raw acoustic measurements, for either passage.
  - Pan and zoom like a map; points are colored by ranking score.
  - Pairs: sides are randomized per trial (the rules put the model's favourite first). From vote 20 on,
    about 1 trial in 20 replays an earlier A/B vote with sides swapped, saved with `repeat_of`, to
    measure consistency (`scripts/analyze_owner_votes.py`). Static clips are loudness-normalized.
  - Clicking a voice plays it and lists its 8 nearest neighbors. "Nearest by" picks the
    distance (`web/neighbors.mjs`): the two visible axes (scaled by spread), all 10 PCs, or all
    components of one speaker embedding (plain Euclidean).
  - Speaker-embedding axes (ECAPA and WavLM speaker, 20 standardized PCs each, recording-cleaned by NAP by default; `--method residual` for the regression residual)
    live in a separate file, `data/explorer/voices-emb.json`, made by
    `scripts/add_embedding_axes.py`. Serve it with `serve_listener.py --explorer
    data/explorer/voices-emb.json` and `build_static.py --explorer data/explorer/voices-emb.json`.
    The model pools ignore these axes (tests prove the pool is identical).
- **Storage.** The session lives in browser `localStorage`, key `voice-reference-us-female-session-v1`
  (schema_version 1: seed, playlist, votes, bookmarks, accent_exclusions).
  - Each vote records timestamp, task, script hash, sentence, answer, and the clip and voice ID on
    each side.
  - The local server **autosaves** the session to `data/sessions/session.json` after every change.
    The page restores from that file when it holds more votes than the browser's copy.
  - If a save would reduce the vote count, the old file is first archived as
    `session-<timestamp>.json`.
  - On a static host the save simply fails silently.
  - **The owner's real votes are in `data/sessions/session.json`** (48 votes at handoff). Treat it as
    precious.
- **Analysis.** Offline Python, never in the browser:
  - acoustic features via openSMILE eGeMAPSv02, with sentence alignment by faster-whisper;
  - PCA;
  - a simulated-listener benchmark of search strategies, in `bench/`.

## Current state

### Works
- Listener at http://127.0.0.1:8765 over the full catalog: **857 voices, 7,688 sentence clips**.
  - 56 of the clips are prepared WAV files on disk. The rest are cut on request from the CLAC ZIP.
  - The 56 prepared clips take precedence over study clips for the same voice and sentence, which
    keeps old vote IDs valid.
- A/B voting, accent hiding and restore, stars, Bradley–Terry ranking, the share link, the
  shared-shortlist view, server autosave and restore, and the voice explorer with PCA and raw axes.
- Styling matches the owner's other sites:
  - black background, Times New Roman, max-width 760px;
  - trans-flag favicon as an inline SVG.
- **Acoustic study, complete.**
  - 911 US female speakers. 679 have both readings accepted, 101 one, 51 none; 742 are paired.
  - Output: one JSON per speaker in `data/clac-study/speakers/`.
- **Cleaned PCA**, the one the explorer uses:
  - Method:
    1. drop the 10 absolute-loudness features plus `equivalentSoundLevel_dBp`;
    2. rank-normalize each feature to normal scores, using the training speakers;
    3. regress each feature on the recording level (log RMS of the raw file) and keep the residual;
    4. fit PCA on the full Grandfather readings of 556 training speakers (seed 71).

    186 speakers are held out.
  - Variance: PC1 23%, PC2 11%, PC3 7%, PC4 7%, PC5 5%.
  - Rank agreement across the two passages: .91, .84, .89, .75, .87.
  - Correlation with recording level, now near zero: +.07, −.13, +.02, −.15, −.16.
  - Interpretation:
    - PC1: spectral tilt, i.e. vocal weight or breathiness vs. the microphone. Still unresolved:
      the owner should listen to the PC1 extremes.
    - PC2: rhythm, and F1/F2 level relative to F0.
    - PC3: pitch together with F1, F2 and F3.
    - PC4: pauses and speaking rate.
    - PC5: formant bandwidths.
- **Literature review**, in `docs/research/preference-learning.md`:
  - Voice taste is mostly personal: only about 25% is shared between listeners for speech.
  - Expected choice noise: 75–90% agreement with one's own taste on random pairs; 0–8% lapses.
  - Recommended model: a GP preference model with information-gain and Thompson acquisition, and
    10–20% random pairs.
  - It also sets out the families of simulated listeners.
- **Benchmark pilot, done.** Run: `bench/`; results in `data/bench/pilot.md` and
  `data/bench/pilot.jsonl`.
  - 800 sessions: 10 listener families × 4 noise levels × 10 strategies × 2 listeners each, with
    200 comparisons per session.

### Pilot results
Comparisons are paired across listeners (n = 72) with 95% bootstrap confidence intervals.
"Accuracy" is the Spearman correlation between the learned ranking and the true taste, divided by
that listener's **ceiling**. The ceiling is the best any model on the 10 components could reach;
many simulated tastes partly use measurements the PCA misses.

1. **The model matters far more than pair picking.** Accuracy at 200 comparisons:

   | Model | Accuracy |
   |---|---|
   | Per-voice Bradley–Terry with no features (the site today) | 0.35 |
   | Rigid ideal-point model (one peak per axis) | 0.65 |
   | GP model | 0.78–0.83 |

   GP vs ideal point: +0.17, CI [+0.13, +0.21].
2. **Smart pair picking is a modest gain.** GP plus information gain (BALD) beats GP on random pairs
   by +0.04 at 200 comparisons, CI [+0.02, +0.07]. That is about 25% fewer comparisons for the same
   accuracy. Below 100 comparisons the difference is not significant.
3. **Favorites and liked areas favor other strategies.**
   - For getting the favorite into the shortlist, Thompson sampling, EUBO and the hybrid beat random:
     regret 0.12–0.14 vs 0.21.
   - For finding every liked area of a listener with 2–4 areas:
     - Thompson sampling and EUBO find about 66%; BALD finds about 47%.
     - Only 14 listeners had several areas, so the intervals are wide.
4. **Two weaknesses.**
   - The "diverse shortlist" (`bench/run.py`, `diverse_shortlist`, spacing of 0.4 × the median
     distance) is nearly identical to the plain top 10: the rule is ineffective.
   - The current hybrid (BALD warm-up, then cycling Thompson, EUBO and BALD) is mediocre at finding
     areas: 0.57.
5. With no real preference, the GP models invent little false confidence: |P − 0.5| ≈ 0.05–0.07.
   The rigid models invent about 0.12.

### Adaptive search (search round 2, 2026-12-14)
Full log, tables and configs: `docs/research/search-round-2.md`; results in
`data/bench/round2/` (git-ignored).
- **Model.** The GP's kernel settings are chosen by EP evidence with a fixed lapse of 0.04
  (`evidence="ep"`). An evidence check against a reference showed the old Fisher and Hessian
  approximations picked the wrong settings 40–70% of the time.
- **Finalist rules.** `mv-f0.3-b2` (maxvar among the top 30% by mean + 2 sd),
  `mix-bald50-modes50-w40` (BALD warm-up, then half BALD, half modes), and `tt-b0.5-e0.15-cov`
  (top-two Thompson with coverage exploration). The kNN-20 shortlist is slightly best.
- **Model upgrades (round 4).** Adding the raw measurements to the PCs (`inputs="pc10+raw"`) is
  the only upgrade that helped every rule (+0.02 composite, higher accuracy), but it finds fewer
  liked areas with two rules. learn_mix finds the most liked areas with the mix rule. ARD, BMA,
  additive kernels and lapse 0.1 did not help.
- **Final comparison** (13 strategies, confirm seeds, 400 comparisons, all families): the
  final winner was **`mix-bald50-modes50-w40+ep-raw`**; the page now runs its learn_mix variant
  (see below). Its composite is 0.765, against 0.711 for
  the provisional mv rule and 0.676 for random. Against mv it gains +0.075 accuracy and +0.167
  liked areas found, with 95% intervals excluding zero. Its worst family is the best of the 13.
  Only raw+learn_mix scored higher (+0.017 accuracy, CI [+0.004, +0.029]). A refit lag of 18
  had no measurable cost.
- **Browser.** `web/gp.mjs` (EP, pc10 and pc10+raw inputs; ARD, learn_mix and additive are not
  ported) and `web/acquire.mjs` (the rules) match Python within 1e-9 to 1e-15 (parity tests in
  `tests/`). Refits run in a second worker and apply 18 votes later (`refitLag`), so the page
  stays responsive. A refit at 400 votes takes about 45 s in Node, more on a phone. Hidden voices
  are masked in every rule.

### Speaker embeddings in the model (2026-12-15)
`docs/research/embeddings-in-model.md` compares pc10+raw (live), pc10, ECAPA 1–10 (`inputs="emb"`)
and pc10+raw+emb (three blocks, learn_mix weights in `hyper["blocks"]`).
- Tastes were drawn from acoustic, ECAPA or mixed features: `bench.run --embedding ECAPA
  --taste-features ...`.
- Results:
  - The three-block model gains a lot on ECAPA tastes (accuracy +0.28).
  - It costs −0.06 accuracy and −0.13 worst family on acoustic tastes at 200 comparisons.
  - It gains no consistent liked areas.
- The live page keeps pc10+raw. Next step: tune the three-block model (ECAPA prior or start
  weight, shortlist geometry) before discarding it.

### In progress / not started
- Done 2026-12-14: learn_mix is ported, and the page uses `mix-bald50-modes50-w40+ep-rawmix` with refit
  lag 18. Against mix+raw it has accuracy +0.020 [+0.008, +0.032], and liked areas are level.
- Set up, not launched: a multi-scale Matern option (`scales="multi"`, Python only) and its tuning
  round, `bench/configs/round3-multiscale-tune.{json,toml}`. See "Round 3 setup" in
  `docs/research/search-round-2.md`. At budget 100 it lost liked areas on multi and idiosyncratic
  tastes; check that first. Since then the grid stage re-profiles (length, fine) after the other
  settings, as the review asked. Summarize with `--reference mix-bald50-modes50-w40+ep-rawmix-lag18`.
  `bench/replay_scales.py` compares single and multi scale on fixed votes.

## Next steps, in priority order
Steps 1 and 2 below are done (see "Adaptive search"). Remaining:
- fit the noise level from the owner's votes once there are about 100 (step 3);
- step 3, then the PC1 listening task and a README refresh.
- Deployment is done (2026-12-14): https://generic-account.github.io/voice-identification/ via GitHub
  Pages, audio as the `site-data` release asset, never in git. See `docs/deploy.md`. The owner
  allows pushes to `main`, which deploy automatically.

Original list:
1. **Finish choosing the search strategy.**
   1. Fix the diverse shortlist: for example, take the best voice per local maximum of the
      posterior mean on a kNN graph, or use a larger spacing.
   2. Redesign the hybrid around BALD plus Thompson sampling, testing 2–3 mix ratios.
   3. Re-run only the contenders: random, gp-bald, gp-thompson, gp-eubo and the new hybrids, with
      `--reps 6 --budget 400`.

   Estimated time: about 1.5–2 hours on 6 workers. Check the "liked areas found" and "worst family"
   tables, not just the averages.
2. **Port the winning strategy to the browser** (`web/`, plain ES modules).
   - Port the GP preference model: Laplace with Fisher scoring, kernel grid selected by evidence.
   - Port the acquisition, keeping its share of random pairs.
   - Feed it the 10 PCA coordinates from `data/explorer/voices.json`.
   - Add a Python-vs-JS parity test.
   - Keep the vote format unchanged, so existing votes seed the model.
3. **Fit the noise level from the owner's real votes**, once there are about 100 or more, and
   re-weight the benchmark's noise grid toward it.
   Then: the owner listens to PC1 extremes; a deployment plan (static host, plus
   `navigator.storage.persist()` and a backup/restore link); refresh the stale README.

## Repo map
- `web/`: the static site, served from disk with no build step.
  - `index.html`
  - `style.css`
  - `listener.mjs`: session, voting, stars, autosave, share link, page boot.
  - `pairs.mjs`: the coverage scheduler.
  - `preferences.mjs`: Bradley–Terry, ranking lists, shortlist link and view.
  - `explorer.mjs`: axis menus, the neighbors panel.
  - `scatter.mjs`: the canvas chart.
  - `gp.mjs`: browser port of the `gp` model in `bench/model.py` (discrete grid, argmax, EP,
    pc10 and pc10+raw). `gp-worker.mjs`, `gp-client.mjs`: the module Worker and its client;
    `gp-refit-worker.mjs`: grid searches for lagged refits. `gp-listener.mjs`: trial history,
    hidden-voice mask, seeds and clip choice for the page. `standardize.mjs`: raw-input scaling. `voices-model.mjs`: its inputs from `voices.json` and votes as comparisons.
    Parity: `bench/export_parity.py` writes `tests/fixtures/gp-parity-*.json` for
    `tests/gp.test.mjs`; `scripts/check_gp_parity.mjs` runs the same check on the real pool, and
    `scripts/time_gp.mjs` times it.
  - `acquire.mjs`: browser port of the round-2 finalists' pair picking from `bench/strategies.py`
    (BALD with its lapse-aware bound, maxvar, modes, top-two Thompson, coverage and random
    exploration, epsilon, mix with warmup). `shortlist.mjs`: the plain, spacing-0.6, kNN-10 and
    kNN-20 shortlists from `bench/run.py`. `geometry.mjs`: voice distances and neighbours for
    both. The worker serves them as `nextPair` and `shortlist` queries (strategy given at
    `init`). Parity: `bench/export_rules_parity.py` writes
    `tests/fixtures/rules-parity-*.json` for `tests/acquire.test.mjs`;
    `scripts/check_rules_parity.mjs` checks the real pool, and `scripts/time_rules.mjs` times it.
- `scripts/` (Python):
  - `serve_listener.py`: the local server (see Run).
  - `clac_archive.py`: inspect or extract from the CLAC ZIP, local or over HTTP ranges.
  - `clac_prepare.py`: Whisper screening plus the 6-voice prepared-clip pilot.
  - `clac_features.py`: the old Praat pitch map; legacy.
  - `clac_study.py`: eGeMAPS extraction for every speaker, read straight from the ZIP; resumable.
  - `clac_study_report.py`: PCA, stability and recording-level confound reports.
  - `clac_explorer_data.py`: exports `data/explorer/voices.json` (axes) and
    `data/explorer/clips.json` (the listening catalog).
- `bench/`: the simulated-listener benchmark (Python and numpy/scipy).
  - `voices.py`: the voice pool.
  - `listeners.py`: 10 taste families plus the noise model.
  - `model.py`: the GP preference engine, where every model is a kernel.
  - `strategies.py`: pair-selection rules.
  - `run.py`: the parallel runner.
  - `summarize.py`: Markdown tables.
- `tests/pairs.test.mjs`: 7 `node:test` tests of scheduler invariants.
- `docs/research/preference-learning.md`: the literature review that sets the benchmark design.
- `README.md`: data download and pipeline commands. **Partly stale**: it still describes the
  removed export button, the Preferences panel and the pitch map.
- `requirements.txt`, `requirements-analysis.txt`: pip pins; there are no other lockfiles.

## Stack and environment
- **Python 3.12.3**, standard library only, for the server.
- **Analysis venv**: on the laptop it lived at `/tmp/voice-clac-venv`, not `.venv`. Installed
  versions: av 16.1.0, faster-whisper 1.2.1, ctranslate2 4.9.3, opensmile 2.6.0, numpy 2.5.5,
  pandas 3.1.2, openpyxl 3.1.5, pypdf 6.6.2, soundfile 0.14.0, scipy 1.18.1.
  - **scipy is required by `bench/` but is not listed in any requirements file.** It was installed
    ad hoc.
  - `requirements-analysis.txt` also pins matplotlib 3.10.3 and praat-parselmouth 0.4.7.
- **Node 18.19.1**, only for the tests (`node --test tests/`). The site has no build and no npm
  dependencies.
- **Browser checks**: Playwright-core 1.51 with system Chrome (`/usr/bin/google-chrome`), from
  ad hoc scripts in a session scratch folder. Those scripts were not kept. Setting this up again is
  optional.
- ffmpeg is not needed: PyAV decodes audio.

### Commands
```sh
# Setup
python3 -m venv .venv
.venv/bin/pip install -r requirements-analysis.txt scipy

# Run the site (dev server, port 8765, localhost only)
python3 scripts/serve_listener.py   # flags: --port --prepared --explorer --study-clips --archive --sessions
# Open http://127.0.0.1:8765. It needs data/CLAC-Dataset.zip, data/explorer/*.json and data/prepared/.

# Test
node --test tests/

# Rebuild the explorer data and listening catalog from the study
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/clac_explorer_data.py

# Rebuild the chosen PCA report
.venv/bin/python scripts/clac_study_report.py --drop level --normalize rank --remove-level \
  --output data/clac-study/report-rank-no-level-resid

# Benchmark (from the repo root; appends to the file and resumes; about 21 min for the pilot on 6 workers)
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m bench.run --reps 2 --budget 200 --workers 6 --out data/bench/pilot.jsonl
.venv/bin/python -m bench.summarize data/bench/pilot.jsonl > data/bench/pilot.md
```
- **Processes stopped at handoff:** the listener on 8765 and a test server on 8766, which used a
  throwaway sessions folder. Restart with the run command above. No benchmark was running.

## Voice data
Everything is under `data/`, which is git-ignored. It was transferred to
`~/incoming/voice-identification/data/`; see the manifest.

| Path | What | Size | Regenerable? |
|---|---|---|---|
| `CLAC-Dataset.zip` | MIT CLAC corpus, original. 16-bit mono WAV at 44.1/48 kHz, real crowdsourced recordings (not TTS). The server reads audio straight from the ZIP; it is never unpacked. | 24 GB | Re-download: `https://data.csail.mit.edu/placesaudio/CLAC-Dataset.zip` |
| `clac-paper.pdf` | Haulcy & Glass 2021; the prompts are parsed from Table 1 | 436 KB | Re-download: see README |
| `clac/`, `quick-clac/` | Small extracted subsets plus `metadata.xlsx` (the speaker workbook) | 75 MB | `scripts/clac_archive.py --extract` |
| `prepared/` | 6-voice pilot: `readings.jsonl`, 56 WAV clips, `voice-features.json` | 22 MB | `clac_prepare.py --write-clips` (Whisper, slow) |
| `clac-study/` | **Full study**: `speakers/*.json` (911 speakers: eGeMAPS plus sentence timings) and all report folders | 161 MB | `clac_study.py`, **many CPU-hours** |
| `clac-study-pilot/`, `clac-study-initial/` | Early study runs | 1.6 MB | Yes |
| `explorer/` | `voices.json` (857 voices × 98 axes) and `clips.json` (7,688 clips) | 3.8 MB | `clac_explorer_data.py`, about 1 min |
| `sessions/session.json` | **The owner's real votes and stars.** Not regenerable. | 24 KB | **No** |
| `bench/` | `pilot.jsonl` and `pilot.md` (results). `pilot-slow-code.jsonl` is a partial run from the slow first version; ignore it. | 2.7 MB | Yes, about 21 min |
| `zip-index.txt`, `*.log`, `*.png` | ZIP listing, server and benchmark logs, old screenshots | small | Yes |

- **Licence:** CLAC is CC BY-SA 4.0 (MIT CSAIL). Attribution is in the site footer.
- **Speakers:** filtered to workbook gender "female" and location "United States (US)". Location is
  a hint, not a dialect label.
- **Left behind:** `data/models/` (142 MB). This is the faster-whisper `base.en` cache from
  Hugging Face, and it downloads again automatically on first use.

## Services, APIs, accounts
- None at runtime: no TTS, no database, no hosting yet. There are **no environment variables or
  secrets**.
- The dataset is a public HTTP download from MIT; the Whisper model comes from Hugging Face. Neither
  needs an account.
- Code lives in the private GitHub repo `generic-account/voice-identification` (SSH remote `origin`).
- For thread control in analysis jobs, set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`.

## Decision log
- **Rust/Wasm scheduler: built, then removed.** It was no faster than JS (189 vs 208 ms on 911
  voices) and had no tests; the owner asked for "no rust at all". Plain JS only.
- **No build step, no frameworks.** Plain ES modules served by a Python stdlib server.
- **Export JSON and text-summary buttons: removed** at the owner's request. They were replaced by the
  share link and the shortlist view. Durability comes from the server autosave instead.
- **PCA cleaning**: the plain PCA was confounded by microphone level (PC1 −.53, PC2 +.61 against the
  log RMS of the raw file).
  - Rank normalization fixed outlier blow-ups. One voice had scored 363 SD on a component because a
    single feature had a robust z of 13,250.
  - The changes were: drop loudness level, rank-normalize, remove recording level.
  - The resulting axes are very similar across cleaning stages (rank r 0.85–0.99).
  - Tilt features were kept, because they also carry voice quality.
- **Listener catalog:** study sentence timings, plus audio cut from the ZIP on request (Python
  `wave` slicing with `?start=&end=` capped at 120 s). This avoids unpacking about 15 GB.
  - Clip IDs are `clac:` plus the first 24 hex characters of the sha256 of a JSON list:
    - prepared clips: `[source path, whisper model, prompt sha256, sentence, start, end]`, in
      `serve_listener.py`, `catalog`;
    - study clips: `["clac-study", speaker, task, prompt sha256, sentence, start, end]`, in
      `clac_explorer_data.py`.

    Both use the same prompt sha256, so clips from either source group by sentence.
  - Prepared clips take precedence for the same voice and sentence, so existing votes keep their
    audio.
- **Stars never feed scoring.** This is the owner's explicit decision.
- **Benchmark design:**
  - Every model is the same GP engine with a different kernel, so comparisons are fair.
  - Listener tastes are defined on the raw measurements or on what the PCA misses, so models are
    tested outside their own assumptions.
  - Each listener gets a ceiling from cross-validated kernel ridge.
- **Benchmark performance:** the first version needed about 40 s per session. It now needs about 9 s,
  with **identical outputs**:
  - scipy replaced a hand-written normal CDF;
  - each unordered pair is scored once;
  - an exact bound skips pairs that cannot win, and it chose the same pair as the full search in
    40 of 40 checks;
  - kernel-scale search reuses unit kernels;
  - Thompson draws use Matheron's rule with a cached prior Cholesky.

## Known issues and gotchas
- **Memory on the laptop was tight** (about 1 GB free), so the benchmark ran 4–6 workers. Each
  worker needs roughly 100 MB.
- The server reads the CLAC ZIP through one shared `ZipFile` behind a lock. Each read takes about
  27 ms; this is fine locally but untested under load.
- The localStorage key, the clip-ID recipe and the `/audio/<task>/<spk>.wav?start&end` URL shape
  must stay stable, or saved votes lose their audio.
- `pairs.mjs` takes about 30 ms per call over 7,688 clips. That is fine, but it scans every vote.
- **Recording quality varies across speakers** (microphones, rooms). It partly drives spectral
  measures and probably the owner's choices too.
- In the shared-shortlist view, pitch figures show only for the 6 prepared voices.
- `bench/listeners.py` samples nuisance settings per listener: lapse, position bias, drift and
  fatigue. Results are averaged over them, not broken down by them.
- `data/bench/pilot-slow-code.jsonl` is stale; do not mix it into summaries.
