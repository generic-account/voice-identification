# Voice identification handoff

Snapshot: December 13, 2026. Workspace: `/home/generic-account/Documents/voice-identification`.

## Goal and user decisions

This is a personal reference finder for a transfeminine user choosing a voice to work toward. Show pairs of voices reading the same text and ask which voice the user would rather use in conversation. Start with voices from speakers who self-reported female gender and a US location. Location is only a proxy for accent. The useful user-facing override is **Outside target accent**, which hides a voice without recording a preference. The user said that filter works for them.

Maintain one continuous playlist, with Grandfather and Rainbow mixed by default and single-passage filters available. The scheduler should start broadly, then occasionally replay promising voices on unheard sentences inline, while leaving room for unfamiliar voices. The user rejected a separate revisit button. For background, Aella's [Study of Us](https://www.studyofus.com/rate?set=w) and [Find Your Type](https://latentface.org/) were reviewed as precedents. The former automatically presents another pair after a vote. Its server-side matching was not established. The latter automatically chooses challengers in a continuous preference flow. The current listener has a coverage scheduler only, not this proposed adaptive policy.

Results should be an explicit ranking, a small chart highlighting preferred voices, and eventually a short feature-based summary supported by actual comparisons. The user previously called the star/bookmark feature and separate Preferences button unnecessary. Existing bookmarks can be kept in saved data for compatibility. The app already has JSON preference export and a human-readable shortlist export. There is no import UI.

The user wants minimal, black, Markdown-like pages, plain typography, clean charts and only functional labels/status text. **Leave substantive public-facing prose for the user to write.** References: [home page](https://generic-account.github.io/), [Speedy Voice Space live](https://generic-account.github.io/speedy-voice-space/), [source](https://github.com/generic-account/speedy-voice-space), and [its architecture](https://github.com/generic-account/speedy-voice-space/blob/main/ARCHITECTURE.md). I inspected both rendered sites in Chrome and cloned the Speedy source at `b9babb9` into `/tmp/voice-speedy-reference`. The home page has a compact serif content column on true black. Speedy Voice Space uses a black page, grayscale controls and charts, and restrained blue accents. It is a static browser bundle with React/TypeScript on the main thread and Rust/Wasm DSP inside a Worker. Its mic worklet is for live capture. This app only plays precomputed clips, so it does not need live capture or a worklet.

**Latest instruction: stop formatting and prioritize this handoff.** Do not treat the UI edits already in the tree as approved final design.

## Git and working tree

Private remote: `git@github.com:generic-account/voice-identification.git`. Local branch `main` tracks `origin/main`. The last commit on both was `66c27f4` (`Start CLAC voice catalog pipeline`). The prototype, research scripts, and Rust/Wasm starter after that commit are **uncommitted** local changes. Do not reset or clean the tree or expect a clone of the remote to contain them. The workspace is the continuity point. `data/` and generated build outputs are ignored. Leave the full dataset, model caches, and generated audio out of Git.

## CLAC and study

- The archive download is complete. `data/CLAC-Dataset.zip` is 25,667,508,660 bytes and the ZIP directory was read successfully. There is no bulk download job to keep running.
- `data/clac/metadata.xlsx` has 1,832 speakers, 916 labeled female, and **911** labeled female with a US location. All 911 have both source WAVs in the archive. Some recordings fail the analysis quality checks.
- The listening pilot is separate from the research cohort. `data/prepared/readings.jsonl`, `data/prepared/clips/`, and `data/prepared/voice-features.json` currently give the listener six voices and 56 usable clips. Do not overwrite this prepared directory with the study output.
- `scripts/clac_archive.py` selects local or remotely ranged ZIP members. `scripts/clac_prepare.py` screens readings and aligns scripted sentences using faster-whisper base.en. It pads clip edges up to 160 ms before and 220 ms after words, with bounds from neighboring word timings. The `speech_start` and `speech_end` fields retain the unpadded estimates.
- `scripts/clac_features.py` supplies the current two-axis pitch chart from whole Grandfather readings: median F0 and 10th–90th percentile pitch span. This chart is provisional. In a six-speaker audit, one pitch-span estimate changed from 8.4 to 18.7 semitones across tracker/settings choices. Do not treat it as a validated voice description.
- `scripts/clac_study.py` extracts eGeMAPSv02 with openSMILE 2.6.0 for full readings and aligned sentences directly from the completed ZIP. Four workers, one model thread each, use the same ASR configuration throughout. Files are written atomically per speaker under `data/clac-study/speakers/`. The study process reads the archive directly and does not write a second copy of its audio. Roughly 15 GiB of free space remained at handoff, so avoid bulk unpacking.
- `scripts/clac_study_report.py` fits standardized PCA on full Grandfather readings from training speakers, then projects held-out speakers' passages and sentences into the same axes. It reports Spearman rank agreement within/between passages and same-voice versus different-voice distances in PC space. It writes charts, loadings, and metrics to CSV. eGeMAPS is a standard baseline, not a validated resonance model or a model of the user's taste. A future resonance experiment should align matched vowels and compare formants in comparable contexts.
- The **80-selected-speaker report is finished** at `data/clac-study/report-80/`. It had 63 speakers with both readings accepted, 47 for fitting and 16 held out. In that small held-out sample, cross-passage Spearman was about .94 for PC1, .71 for PC2, and .89 for PC3. Median between-passage distance was 3.11 for the same voice and 9.00 for different voices (first five PCs, arbitrary standardized units). Within-passage agreement varied by axis. Rainbow has only one sentence pair in this report. Do not infer perceptual meaning or final results from the first two PCs alone. See `pca-passages.png`, `feature-stability.png`, `pc-stability.csv`, `loadings.csv`, and `pca-displacement.csv`.

## Background process and restart

The full study was **already detached** via a new process session and has PPID 1. I left it running as requested. The runner PID and process group were both **341163** at handoff, recorded in `data/clac-study/run.pid`. At the snapshot, about **126 of 911** speaker checkpoints existed. After finishing all speakers, the runner invokes the report script and writes `data/clac-study/report/`. Throughput was roughly eight voices/minute, so expect about 1 hour 40 minutes from that snapshot if the rate holds. No need to babysit the shell.

```sh
tail -f data/clac-study/run.log
find data/clac-study/speakers -name '*.json' | wc -l
ps -p "$(cat data/clac-study/run.pid)" -o pid,ppid,pgid,sid,etime,stat,comm
```

If a temporary pause is needed, first verify that the PID still exists and that its PGID equals the recorded PID. The following signals are for the **entire verified study process group**, including workers. A suspended group holds its RAM. Avoid signaling any unrelated group or launching a second extractor against the same output directory.

```sh
study_pid=$(cat data/clac-study/run.pid)
kill -STOP -- "-$study_pid"    # suspend the existing group
kill -CONT -- "-$study_pid"    # resume it
```

If the machine needs its memory back, terminate the verified group with `kill -TERM -- "-$study_pid"` while it is running. A few in-flight speakers may be repeated, but completed JSON files survive. A leftover `.json.part` is ignored and replaced on retry. To resume after termination or reboot, use the same output and seed (default `20261213`). This is a foreground example; detach it with a new session and redirect stdout/stderr if you want it to survive terminal closure.

```sh
# Current environment, if it still exists:
study_python=/tmp/voice-clac-venv/bin/python
# Otherwise create a new Python 3.12 venv and install requirements-analysis.txt.
# The base.en cache is in data/models/.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$study_python" scripts/clac_study.py \
  --archive data/CLAC-Dataset.zip --workers 4
OPENBLAS_NUM_THREADS=1 "$study_python" scripts/clac_study_report.py
```

## Listener and unfinished Rust/Wasm start

The working prototype is plain HTML/CSS/ES modules under `web/`, served on localhost through `scripts/serve_listener.py`. The browser saves the session on its origin under `voice-reference-us-female-session-v1`. Keep the address `http://127.0.0.1:8765/`, the storage key, the versioned JSON, and stable clip IDs to retain votes across iterations. The server was responding at handoff and was previously detached separately from the study. Restart only the listener if its routes need updating:

```sh
python3 scripts/serve_listener.py
```

Features already verified in Chrome before the interrupted Rust changes: playback, mixed passages with matched sentences, the accent filter, persistence, ranking and pitch chart, and both export formats. An old preview is in `data/preferences-preview.png`. It represents the original light styling, not the target aesthetic.

Started just before the handoff request:

- `listener-core/` is a pure Rust scheduler crate with a wasm-bindgen JSON boundary. It ports the existing coverage scheduler, including mixed alternation, exact clip-pair deduplication, prior voice-pair avoidance, and deterministic seeded placement. Ranking is still JS. The `wasm32-unknown-unknown` release build **succeeded**, but native checks, JS/Rust parity over saved/pilot sessions, and the worker path in Chrome are not yet verified.
- `scripts/build_listener_wasm.sh` generates `web/wasm/` using matching `wasm-bindgen 0.2.125`. The raw Wasm exists under `listener-core/target/`, but generated browser bindings were **not** present at handoff. A CLI binary is currently in `/tmp/voice-wasm-bindgen/wasm-bindgen`. Set `WASM_BINDGEN=/tmp/voice-wasm-bindgen/wasm-bindgen` and run `sh scripts/build_listener_wasm.sh` or install the matching CLI. Restart the listener so it serves the newly allowed Worker and Wasm assets.
- `web/pair-worker.mjs` owns the Wasm module. `web/pair-client.mjs` verifies returned clip IDs and falls back to the existing JS scheduler when the worker or Wasm is unavailable. `web/listener.mjs` now awaits pair selection and ignores stale requests. The detached listener may still have the old Python route whitelist in memory, so a page response alone does not show that the Worker is being served.
- The HTML was partially simplified before the stop request: heading and prompt are compact, Preferences is inline/open, and the star and top Preferences link are gone. Existing saved bookmarks remain accessible if any exist. The stylesheet was **not rewritten** and still uses the prototype's warm light palette. No further styling was attempted after the stop instruction.

## Order of work when resuming

1. Inspect the study log and 80-speaker report. When the full run completes, compare replication of axes across passages and within sentences, inspect the loadings and outliers, and listen to real voices at each end before naming axes. The intended browser chart should visualize only features we can explain, with preferences highlighted.
2. Finish verifying the existing Wasm starter before changing algorithms. Generate bindings, verify the worker actually loads Wasm in Chrome, compare Wasm vs. JS pair output on the same catalog and persisted votes, and run `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo test`, and `cargo doc --no-deps` from `listener-core/`. Ensure matching prompts, accent restoration, exports, and saved browser data still work.
3. When the user resumes formatting, match the two reference sites using true black, type and spacing from the homepage, a legible compact plot, simple controls and short labels. No promotional text or new copy sections. Keep working locally and let the user review the screenshot. Static deployment is a later step and requires an appropriate clip subset and its attribution.
4. Expand the listener pilot beyond six voices using prepared, screened clips. Then add the inline adaptive scheduler and an evidence-based preferences summary. Preserve same-sentence A/B pairs, use fresh clips to check favorites, and keep exploration. Keep PCA/measurement preparation offline. The browser can consume a versioned catalog and cached study features. Leaving the experimental study running does not require any browser changes.
