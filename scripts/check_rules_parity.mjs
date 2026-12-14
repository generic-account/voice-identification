// Check web/acquire.mjs and web/shortlist.mjs against a Python reference for the real pool.
//
//   OPENBLAS_NUM_THREADS=1 .venv/bin/python -m bench.export_rules_parity \
//       --voices data/explorer/voices.json --out "$TMPDIR/rules-parity-real.json"
//   node scripts/check_rules_parity.mjs data/explorer/voices.json "$TMPDIR/rules-parity-real.json"
//
// The reference holds the pool it was made from; the voices file only confirms it is the same
// pool (same IDs and components). Prints error sizes and match counts, never voice data.
import { readFileSync } from "node:fs";
import { poolFromVoices } from "../web/voices-model.mjs";
import { Checker, SCORE_TOLERANCE } from "../tests/acquire-parity.mjs";

const [voicesPath, referencePath] = process.argv.slice(2);
if (!voicesPath || !referencePath) {
  console.error("usage: node scripts/check_rules_parity.mjs <voices.json> <reference.json>");
  process.exit(2);
}
const pool = poolFromVoices(JSON.parse(readFileSync(voicesPath, "utf8")));
const reference = JSON.parse(readFileSync(referencePath, "utf8"));
const samePool = reference.ids?.length === pool.n && reference.ids.every((id, i) => id === pool.ids[i])
  && reference.pcs.every((row, i) => row.every((value, k) => value === pool.pcs[i * pool.d + k]));
if (!samePool) {
  console.error("the reference was not made from this voices file");
  process.exit(1);
}

const checker = new Checker(reference);
const started = performance.now();
for (const state of reference.states) {
  checker.check(state);
  console.log(`checked ${state.label} (T = ${state.T})`);
}
console.log(`\n${reference.states.length} states in ${((performance.now() - started) / 1000).toFixed(1)} s`);
console.log(`choices matched: ${checker.counts.matched} of ${checker.counts.choices} `
  + `(${checker.counts.randomPairs} numpy random pairs checked for validity only); `
  + `${checker.counts.shortlists} shortlist sets`);
console.log("largest relative errors:");
for (const [name, value] of Object.entries(checker.errors)) {
  const flag = name === "modelMean" ? "" : value < SCORE_TOLERANCE ? "" : "  <-- above 1e-9";
  console.log(`  ${name.padEnd(15)} ${value.toExponential(2)}${flag}`);
}
if (checker.mismatches.length) {
  console.log("\nmismatches:");
  for (const line of checker.mismatches) console.log(`  ${line}`);
  process.exitCode = 1;
}
