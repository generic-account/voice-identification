// Compare web/gp.mjs with bench/model.py on the real voice pool. Not part of `node --test`.
//
//   OPENBLAS_NUM_THREADS=1 .venv/bin/python -m bench.export_parity \
//       --voices data/explorer/voices.json --out "$TMPDIR/gp-parity-real.json"
//   node scripts/check_gp_parity.mjs data/explorer/voices.json "$TMPDIR/gp-parity-real.json"
//
// The reference file holds data derived from data/: keep it in a scratch folder, never commit it.
// Prints only summary numbers. Exit code 1 on any mismatch.
import { existsSync, readFileSync } from "node:fs";
import { poolFromVoices } from "../web/voices-model.mjs";
import { GpSpace } from "../web/gp.mjs";
import { TOLERANCE, compareCase } from "../tests/gp-parity.mjs";

const [voicesPath = "data/explorer/voices.json", referencePath] = process.argv.slice(2);
if (!existsSync(voicesPath) || !referencePath || !existsSync(referencePath)) {
  console.log(`skipped: needs ${voicesPath} and a reference from bench/export_parity.py --voices`);
  process.exit(0);
}
const pool = poolFromVoices(JSON.parse(readFileSync(voicesPath, "utf8")));
const reference = JSON.parse(readFileSync(referencePath, "utf8"));
let failed = false;

// The JS loader must build exactly the pool that load_pool built.
const sameIds = pool.ids.length === reference.ids.length && pool.ids.every((id, i) => id === reference.ids[i]);
const samePcs = sameIds && reference.pcs.every((row, i) => row.every((value, k) => pool.pcs[i * pool.d + k] === value));
console.log(`pool: ${pool.n} voices × ${pool.d} components; ids ${sameIds ? "match" : "DIFFER"}, values ${samePcs ? "match" : "DIFFER"}`);
failed ||= !sameIds || !samePcs;

const space = new GpSpace(pool.pcs, pool.n, pool.d);
for (const testCase of reference.cases) {
  const started = performance.now();
  const result = compareCase(space, testCase);
  const seconds = ((performance.now() - started) / 1000).toFixed(1);
  const errors = Object.entries(result.errors).map(([name, error]) => `${name} ${error.toExponential(1)}`).join(", ");
  console.log(`${testCase.name}: ${result.checkpoints} checkpoints, ${testCase.comparisons.length} comparisons, ${seconds} s`);
  console.log(`  max relative error: ${errors}`);
  for (const mismatch of result.mismatches) console.log(`  MISMATCH ${mismatch}`);
  failed ||= result.mismatches.length > 0 || Object.values(result.errors).some(error => !(error < TOLERANCE));
}
console.log(failed ? "FAILED" : `ok (tolerance ${TOLERANCE})`);
process.exit(failed ? 1 : 0);
