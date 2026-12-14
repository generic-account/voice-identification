// Compare web/gp.mjs with bench/model.py on the real voice pool. Not part of `node --test`.
//
//   OPENBLAS_NUM_THREADS=1 .venv/bin/python -m bench.export_parity \
//       --voices data/explorer/voices.json --out "$TMPDIR/gp-parity-real.json"
//   node scripts/check_gp_parity.mjs data/explorer/voices.json "$TMPDIR/gp-parity-real.json"
//
// To generate and check the raw reference in a temporary directory under .hub/tmp:
//   BENCH_PYTHON=.venv/bin/python node scripts/check_gp_parity.mjs --raw [voices.json]
//
// The reference file holds data derived from data/: keep it in a scratch folder, never commit it.
// Prints only summary numbers. Exit code 1 on any mismatch.
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { resolve } from "node:path";
import { poolFromVoices } from "../web/voices-model.mjs";
import { GpSpace } from "../web/gp.mjs";
import { TOLERANCE, compareCase, maxAbsolute } from "../tests/gp-parity.mjs";

const args = process.argv.slice(2);
const rawMode = args[0] === "--raw";
if (rawMode) args.shift();
const [voicesPath = "data/explorer/voices.json", referencePath] = args;
if (!existsSync(voicesPath) || (!rawMode && (!referencePath || !existsSync(referencePath)))) {
  console.log("skipped: missing voices.json or Python reference");
  process.exit(0);
}
const pool = poolFromVoices(JSON.parse(readFileSync(voicesPath, "utf8")));

function rawReference() {
  const scratch = resolve(".hub/tmp");
  mkdirSync(scratch, { recursive: true });
  const directory = mkdtempSync(resolve(scratch, "gp-parity-"));
  try {
    const out = resolve(directory, "reference.json");
    const python = process.env.BENCH_PYTHON ?? (existsSync(".venv/bin/python") ? ".venv/bin/python" : "python3");
    const result = spawnSync(python, ["-m", "bench.export_parity", "--voices", voicesPath, "--raw", "--out", out],
      { env: { ...process.env, OPENBLAS_NUM_THREADS: "1" }, stdio: "ignore" });
    if (result.error) throw result.error;
    if (result.status !== 0) throw new Error(`Python parity export failed (status ${result.status})`);
    return JSON.parse(readFileSync(out, "utf8"));
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
}

const reference = rawMode ? rawReference() : JSON.parse(readFileSync(referencePath, "utf8"));
let failed = false;

// The JS loader must build exactly the pool that load_pool built.
const sameIds = pool.ids.length === reference.ids.length && pool.ids.every((id, i) => id === reference.ids[i]);
const samePcs = sameIds && reference.pcs.every((row, i) => row.every((value, k) => pool.pcs[i * pool.d + k] === value));
console.log(`pool: ${pool.n} voices × ${pool.d} components; ids ${sameIds ? "match" : "DIFFER"}, values ${samePcs ? "match" : "DIFFER"}`);
failed ||= !sameIds || !samePcs;

if (reference.raw) {
  const sameNames = JSON.stringify(pool.rawNames) === JSON.stringify(reference.raw_names);
  const rawError = maxAbsolute(pool.raw, reference.raw.flat());
  console.log(`raw: ${pool.rawNames.length} measurements, labels ${sameNames ? "match" : "DIFFER"}, max absolute error ${rawError.toExponential(3)}`);
  failed ||= !sameNames || !(rawError < 1e-12);
}

const space = new GpSpace(pool.pcs, pool.n, pool.d, reference.raw ? pool : undefined);
for (const testCase of reference.cases) {
  const started = performance.now();
  const result = compareCase(space, testCase);
  const seconds = ((performance.now() - started) / 1000).toFixed(1);
  const errors = Object.entries(result.errors).map(([name, error]) => `${name} ${error.toExponential(1)}`).join(", ");
  console.log(`${testCase.name}: ${result.checkpoints} checkpoints, ${testCase.comparisons.length} comparisons, ${seconds} s`);
  console.log(`  max relative error: ${errors}`);
  console.log(`  mean max absolute error ${result.meanAbsolute.toExponential(3)}, exact mismatches ${result.mismatches.length}`);
  if (testCase.options.inputs === "pc10+raw") failed ||= !(result.meanAbsolute < 1e-9);
  failed ||= result.mismatches.length > 0 || Object.values(result.errors).some(error => !(error < TOLERANCE));
}
console.log(failed ? "FAILED" : `ok (tolerance ${TOLERANCE})`);
process.exit(failed ? 1 : 0);
