// Compare web/gp.mjs with bench/model.py on the real voice pool. Not part of `node --test`.
//
//   OPENBLAS_NUM_THREADS=1 .venv/bin/python -m bench.export_parity \
//       --voices data/explorer/voices.json --out "$TMPDIR/gp-parity-real.json"
//   node scripts/check_gp_parity.mjs data/explorer/voices.json "$TMPDIR/gp-parity-real.json"
//
// To generate and check the raw reference in a temporary directory under .hub/tmp:
//   BENCH_PYTHON=.venv/bin/python node scripts/check_gp_parity.mjs --raw [voices.json]
//
// Use --rawmix for learned-mix parity through T=100, or --time-rawmix T to time
// standalone grid and learned-mix refits on the same simulated votes (T=100, 200, or 400).
//
// The reference file holds data derived from data/: keep it in a scratch folder, never commit it.
// Prints only summary numbers. Exit code 1 on any mismatch.
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { resolve } from "node:path";
import { poolFromVoices } from "../web/voices-model.mjs";
import { GpModel, GpSpace, makeRng } from "../web/gp.mjs";
import { TOLERANCE, compareCase, maxAbsolute } from "../tests/gp-parity.mjs";

const args = process.argv.slice(2);
const mode = args[0]?.startsWith("--") ? args.shift() : undefined;
const rawMode = mode === "--raw" || mode === "--rawmix";
const timingMode = mode === "--time-rawmix";
const count = timingMode ? Number(args.shift()) : 0;
if (timingMode && ![100, 200, 400].includes(count)) throw new Error("expected T=100, 200, or 400");
const [voicesPath = "data/explorer/voices.json", referencePath] = args;
if (!existsSync(voicesPath) || (!rawMode && !timingMode && (!referencePath || !existsSync(referencePath)))) {
  console.log("skipped: missing voices.json or Python reference");
  process.exit(0);
}
const pool = poolFromVoices(JSON.parse(readFileSync(voicesPath, "utf8")));

if (timingMode) {
  const space = new GpSpace(pool.pcs, pool.n, pool.d, pool);
  const rng = makeRng(5);
  const comparisons = Array.from({ length: count }, () => {
    const first = Math.floor(rng.uniform() * pool.n);
    const second = (first + 1 + Math.floor(rng.uniform() * (pool.n - 1))) % pool.n;
    const taste = i => pool.pcs[i * pool.d] - pool.pcs[i * pool.d + 2];
    return [first, second, taste(first) - taste(second) + rng.normal() > 0];
  });
  for (const learnMix of [false, true]) {
    const model = new GpModel(space, { evidence: "ep", inputs: "pc10+raw", learnMix });
    for (const vote of comparisons) model._record(...vote);
    const start = performance.now();
    model.refit();
    console.log(`T=${count} ${learnMix ? "learned mix" : "grid"}: ${((performance.now() - start) / 1000).toFixed(3)} s`);
  }
  process.exit(0);
}

function rawReference() {
  const scratch = resolve(".hub/tmp");
  mkdirSync(scratch, { recursive: true });
  const directory = mkdtempSync(resolve(scratch, "gp-parity-"));
  try {
    const out = resolve(directory, "reference.json");
    const python = process.env.BENCH_PYTHON ?? (existsSync(".venv/bin/python") ? ".venv/bin/python" : "python3");
    const result = spawnSync(python, ["-m", "bench.export_parity", "--voices", voicesPath, mode, "--out", out],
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
