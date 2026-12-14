# Rules for agents in this repo

Read `HANDOFF.md` first: it covers goal, state, results and next steps.

## Data and privacy
- `data/` is git-ignored and stays out of git: the CLAC corpus, derived data, and the owner's votes.
  Never commit audio or `data/` contents.
- `data/sessions/session.json` holds the owner's real votes and stars, and cannot be regenerated.
  Never delete or overwrite it, and never run tests against it. Use a throwaway folder:
  `serve_listener.py --port 8766 --sessions <tmp dir>`.
- Never unpack the whole CLAC ZIP. Read members directly from it, as the scripts already do.
- Attribution must stay on the site: CLAC is CC BY-SA 4.0, Haulcy & Glass 2021.

## Compatibility the owner's votes depend on
Keep these stable unless you migrate saved data:
- the localStorage key `voice-reference-us-female-session-v1`;
- the session schema_version 1 fields;
- the clip-ID hash recipes in `serve_listener.py` and `clac_explorer_data.py`;
- the `/audio/<task>/<speaker>.wav?start=&end=` URL shape.

## Product decisions already made by the owner
- Plain HTML, CSS and ES modules with no build step, served by a Python stdlib server. No Rust, Wasm
  or frameworks.
- Stars are for saving and sharing only. They never affect ranking or the preference model.
- No import button. One export exists: "Download votes" saves the session JSON so the owner can hand
  their votes over for analysis (owner's request, 2026-12-14). Sharing uses `#shortlist=…&starred=…`
  links; on Pages, votes live in browser storage.
- The explorer offers only the cleaned PCA (`rank:level:resid`) plus raw measurements.
- Style matches the owner's other sites: black, Times New Roman, 760px column, trans-flag favicon.
- The search must not push the owner along one or two axes. Model choices must be justified by the
  benchmark in `bench/`, including the "liked areas found" and "worst family" results, not just
  averages.
- Leave substantive public-facing prose for the owner to write.

## Working practice
- Heavy computation (feature extraction, PCA, benchmarks) runs offline in Python. The browser only
  scores and schedules.
- Set `OPENBLAS_NUM_THREADS=1` for multi-process numpy jobs.
- Run `node --test tests/` after changing `web/pairs.mjs`. Check UI changes in a real browser: render
  the page and look at the console.
- Commit only when the owner asks, on a branch, never on `main`.
