# Voice identification

A personal voice reference finder. The first stage prepares matched American English listening comparisons from MIT's Crowdsourced Language Assessment Corpus (CLAC). The catalog can cover the full usable pool while a small subset is used to test the workflow.

## Get the data

CLAC is distributed under CC BY-SA 4.0. See the [MIT corpus page](https://sls.csail.mit.edu/downloads/clac/) and [Haulcy and Glass (2021)](https://www.isca-archive.org/interspeech_2021/haulcy21_interspeech.html). Keep the archive, source audio, model cache, and generated manifests under the ignored `data/` directory.

```sh
mkdir -p data
curl --fail --location --retry 5 --continue-at - \
  --output data/CLAC-Dataset.zip https://data.csail.mit.edu/placesaudio/CLAC-Dataset.zip
curl --fail --location --output data/clac-paper.pdf \
  https://www.isca-archive.org/interspeech_2021/haulcy21_interspeech.pdf
```

The archive is 23.9 GiB. Extract only the workbook, Grandfather and Rainbow readings, and Cookie Theft descriptions. For a small pilot, use `--remote` and one or more `--speaker` options to fetch specific members before the full ZIP is available.

```sh
python3 scripts/clac_archive.py --remote --extract --speaker spk1 --speaker spk2
# Once the full archive is available:
python3 scripts/clac_archive.py --extract
```

## Screen readings and split sentences

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/clac_prepare.py --metadata-only
.venv/bin/python scripts/clac_prepare.py --us-only --gender female --limit 24 --write-clips
```

Remove `--limit 24` to prepare all available speakers that match the filters. Use `--speaker spk123` to inspect a specific speaker; repeat the option for more speakers. The first run fetches the Whisper model. Use a separate `--output` directory when comparing models or screening runs.

- `data/prepared/metadata-summary.json` lists workbook columns, coverage, and any country counts. The paper reports speaker location; use it as a US-first browsing hint, not a dialect label.
- `data/prepared/readings.jsonl` has one row per voice and scripted task. The script reads the canonical prompts from Table 1 in the paper and matches them to locally generated word timestamps. Sentence IDs refer to positions in the source prompt. Match task and sentence IDs when constructing an A/B comparison.
- `data/prepared/clips/` optionally contains WAV cuts for candidate sentences. A reading can yield usable sentences even if other boundaries need review. Use the manifest as the current run's source of truth. Review flags reflect script mismatch, unreliable boundary words, and simple level checks. They are screening heuristics and need listening validation.

Use different Grandfather sentences for early comparisons, reserve Rainbow for a separate scripted check, and use the Cookie Theft recording to hear less scripted delivery. Each reading stays linked to the original audio for later measurements.

## Listen locally

From the repository root, run:

```sh
python3 scripts/serve_listener.py
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The listener reads `data/prepared/readings.jsonl` and its exported WAVs on load. Use `--prepared` to point at another preparation run and `--port` to change ports. Generate clips with `--write-clips` before using the listener.

Each comparison uses two voices reading the same sentence. The initial schedule gives voices with fewer comparisons priority and presents unfamiliar voice pairs when possible. Choose A, B, Both, Neither, or Skip. A star saves a clip for later. The browser saves the session on this origin, and **Export preferences** downloads the saved data as versioned JSON. Votes use stable clip IDs and record which clip was presented on each side. To send someone a readable list of your top voices, open **Preferences** and choose **Download shareable summary**. The summary includes vote counts, CLAC voice IDs, and available pitch measurements.

The default **All passages** playlist alternates Grandfather and Rainbow while both have unused pairs. Each comparison still uses the same sentence on both sides. The playlist menu can limit comparisons to either passage, and votes always record the passage played. The listener runs on localhost and pairs recordings from speakers who reported female gender and a US location in the workbook. Location is a starting point for American English discovery. Use **Outside target accent** to hide a voice from future pairs separately from the listening votes. Hidden voices can be restored. Rerun preparation with the documented filters if the manifest is from an older version without gender metadata.

Open **Preferences** for the live ranking and pitch map. The ranking fits a regularized Bradley–Terry model to A/B choices and shows direct wins and losses. Both, Neither, Skip, and accent exclusions are kept separately. The map uses median F0 in Hz and the 10th–90th percentile F0 span in semitones. It marks voices with more wins than losses and rings bookmarked voices. It does not predict which pitch you will prefer.

Generate the map from the original Grandfather WAVs after preparing the clips:

```sh
.venv/bin/python scripts/clac_features.py
```

Use the same `--input` and `--prepared` directories as in the preparation run, interpreting `--prepared` as the preparation script's `--output`. Refresh the listener to load new measurements.

## Offline acoustic stability study

Install `requirements-analysis.txt` in the preparation environment. The study reads
the two original recordings per US-based female speaker directly from the completed
CLAC ZIP. It checkpoints one JSON file per speaker, so rerunning a command resumes
unfinished work. Omit `--archive` to use the smaller set of locally extracted WAVs
for a smoke test. The Whisper model cache from clip preparation is required.

```sh
.venv/bin/pip install -r requirements-analysis.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/clac_study.py \
  --archive data/CLAC-Dataset.zip --limit 80 --workers 4
.venv/bin/python scripts/clac_study_report.py --output data/clac-study/report-80
# Omit --limit for the full eligible cohort and use the same checkpoint directory.
```

The report fits standardized PCA on full Grandfather readings from training speakers
and projects both passages and their aligned sentences for held-out speakers without
refitting. Feature and PC CSVs show rank correlation across full passages and median
rank correlation across sentence pairs within each passage. The sentence-pair counts
reflect accepted boundaries and the minimum duration of 1.5 seconds. Cross-passage
agreement includes differences in text, delivery, and recording quality. The plots
are exploratory, and neither the raw descriptors nor the PCA scores are added to
the listener automatically.

`pca-displacement.csv` compares how far the same voice moves with the typical
distance between different voices, using up to the first five PCs.
