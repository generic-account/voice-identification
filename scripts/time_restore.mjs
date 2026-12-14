// Time GpModel.restore at several history lengths, with and without refit lag.
//
//   node scripts/time_restore.mjs [data/explorer/voices.json]
//
// Prints timings only, never voice data.
import { existsSync, readFileSync } from "node:fs";
import { GpModel, GpSpace, makeRng } from "../web/gp.mjs";
import { poolFromVoices } from "../web/voices-model.mjs";

const voicesPath = process.argv[2] ?? "data/explorer/voices.json";
if (!existsSync(voicesPath)) throw new Error(`${voicesPath} not found`);
const { pcs, n, d } = poolFromVoices(JSON.parse(readFileSync(voicesPath, "utf8")));
const space = new GpSpace(pcs, n, d);
const rng = makeRng("time-restore");
const taste = Array.from({ length: n }, (_, i) => pcs[i * d] / 2 - pcs[i * d + 2] / 3);
const comparisons = [];
for (let t = 0; t < 400; t++) {
  const i = Math.floor(rng.uniform() * n);
  const j = (i + 1 + Math.floor(rng.uniform() * (n - 1))) % n;
  comparisons.push([i, j, taste[i] - taste[j] + rng.normal() > 0]);
}
for (const T of (process.argv[3] ?? "105,205").split(",").map(Number)) {
  for (const refitLag of [0, 18]) {
    const started = performance.now();
    const model = new GpModel(space, { evidence: "ep", refitLag }).restore(comparisons.slice(0, T));
    const seconds = (performance.now() - started) / 1000;
    console.log(`T=${T} lag=${refitLag}: ${seconds.toFixed(1)} s, applied ${model.refitApplications.length}, pending ${model._pendingRefits.length}`);
  }
}
