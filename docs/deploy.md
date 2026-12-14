# Deploy the voice listener

GitHub Pages serves the files at `https://<owner>.github.io/voice-identification/`. The listener
uses relative URLs and runs as plain HTML, CSS, and ES modules.

## Build the release asset

From the repository root, use Python 3.11 or later and install `soundfile` from
`requirements.txt`. The SoundFile wheels include libsndfile with MP3 support on common platforms.
The input directory needs `CLAC-Dataset.zip`, `prepared/`, and `explorer/{clips,voices}.json`.

```sh
python -m pip install soundfile==0.14.0
python scripts/build_static.py
```

For inputs stored elsewhere, pass `--data-dir /path/to/data`. The builder writes `data/site/`
and `data/site.tar.gz` in the working checkout. Run the same command to resume an interrupted
build. The builder writes each MP3 atomically and reuses completed files. Use a fresh output
directory with `--output` if the source WAVs have changed under the same clip IDs. Use
`--sample-voices 30` to preview a smaller site under `data/site-sample/`.

The bundle contains the static pages, catalog, explorer data, and 64 kbps mono MP3 sentence
excerpts. Every excerpt is normalized to -20 LUFS (ITU-R BS.1770 gating) with a -1 dBFS peak
ceiling, so recording level does not sway choices; changing these settings re-encodes all clips. `manifest.json` records the byte size and SHA-256 of the catalog, explorer data, and
every MP3. The workflow checks these before deployment. Explorer playback on Pages uses the
published sentence excerpts.

Audio and generated `data/` stay out of Git. The bundle's CLAC recordings and derivatives are
distributed under CC BY-SA 4.0. The page footer credits Haulcy & Glass (2021), links to MIT CLAC
and the license, and identifies the audio as excerpts.

## Publish and deploy

1. Merge the Pages workflow and site code to `main`. In the repository, set **Settings → Pages →
   Build and deployment → Source** to **GitHub Actions**. If the repository is private, check that
   the GitHub plan supports Pages and that the site's visibility is public. [GitHub Pages
   publishing settings](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)
2. With `gh` authenticated to the repository, create the `site-data` release and attach the full
   build. The filename must be `site.tar.gz`.

   ```sh
   gh release create site-data data/site.tar.gz --target main --title "Voice listener site data" \
     --notes "Includes CC BY-SA 4.0 sentence excerpts from MIT CLAC (Haulcy & Glass, 2021) and derived explorer data. Source and license are linked in the site footer."
   ```

   For later data updates, replace the asset on the existing release.

   ```sh
   gh release upload site-data data/site.tar.gz --clobber
   ```

3. Nothing needs clicking. Pushes to `main` that change `web/` or the workflow deploy
   automatically, using the latest `web/` files with the data from the release. After replacing
   only the release asset, start a deploy through the API:

   ```sh
   gh api -X POST repos/<owner>/voice-identification/actions/workflows/pages.yml/dispatches -f ref=main
   ```

Votes and stars made on Pages stay in the user's browser profile for the Pages origin.
Browsers keep the local listener's session under its localhost origin, so the owner's existing
votes stay there. The release bundle contains only the site and its public listening data.

## Current deployment

Live since 2026-12-14 at https://generic-account.github.io/voice-identification/ (Pages source:
GitHub Actions; the `github-pages` environment deploys from `main` only). The `site-data` release
holds the full build: 7,688 clips, 857 voices, a 333 MB bundle, 342 MB unpacked. The owner's
earlier localhost votes were not migrated (owner's decision); on Pages, votes live only in
browser storage, which the owner accepted.

Since 2026-12-14 the live explorer data comes from `data/explorer/voices-emb.json` (the PCA and
measurements plus 20 ECAPA and 20 WavLM speaker-embedding axes; see
`scripts/add_embedding_axes.py`). Rebuild with
`python scripts/build_static.py --explorer data/explorer/voices-emb.json` to keep them.
