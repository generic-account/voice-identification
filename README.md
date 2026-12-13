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
.venv/bin/python scripts/clac_prepare.py --us-only --limit 24 --write-clips
```

Remove `--limit 24` for the full catalog. Use `--speaker spk123` to inspect a specific speaker; repeat the option for more speakers. The first run fetches the Whisper model. Use a separate `--output` directory when comparing models or screening runs.

- `data/prepared/metadata-summary.json` lists workbook columns, coverage, and any country counts. The paper reports speaker location; use it as a US-first browsing hint, not a dialect label.
- `data/prepared/readings.jsonl` has one row per voice and scripted task. The script reads the canonical prompts from Table 1 in the paper and matches them to locally generated word timestamps. Sentence IDs refer to positions in the source prompt. Match task and sentence IDs when constructing an A/B comparison.
- `data/prepared/clips/` optionally contains WAV cuts for candidate sentences. A reading can yield usable sentences even if other boundaries need review. Use the manifest as the current run's source of truth. Review flags reflect script mismatch, unreliable boundary words, and simple level checks. They are screening heuristics and need listening validation.

Use different Grandfather sentences for early comparisons, reserve Rainbow for a separate scripted check, and use the Cookie Theft recording to hear less scripted delivery. Each reading stays linked to the original audio for later measurements.
