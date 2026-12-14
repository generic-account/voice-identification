// Shortlists of liked voices from the posterior mean: a port of `shortlist_variants` in
// bench/run.py for the variants that did best in round 2 (kNN-20, kNN-10, spacing 0.6), plus
// the plain top 10 as a fallback.
//
// - plain: the 10 highest posterior means.
// - spacing-<s>: down the ranking, skip any voice closer than s × the median voice distance
//   (the kernel's median, GpSpace.medianDistance) to one already listed; top up with plain.
// - knn-<k>: voices ranked above all of their k nearest neighbours (local maxima of the
//   predicted taste), best first; top up with plain.
//
// Distances come from PoolGeometry (uncentered components, as bench/run.py pc_distance).
// Parity: Python ranks with np.argsort(-mean), whose order among exactly equal means is
// unspecified (an unstable sort). Here equal means keep index order, so lists can differ from
// Python's only when means tie exactly, e.g. before any comparison (all means 0).

export const SHORTLIST = 10;
export const VARIANTS = Object.freeze(["plain", "spacing-0.6", "knn-10", "knn-20"]);

// Voices by posterior mean, highest first (ties by index).
export function ranking(mean) {
  const order = Int32Array.from(mean, (_, i) => i);
  return order.sort((a, b) => (mean[b] - mean[a]) || (a - b));
}

// bench/run.py spaced: greedy, in ranking order, at least `spacing` from every chosen voice.
export function spaced(order, distance, n, spacing, size = SHORTLIST) {
  const chosen = [];
  for (const i of order) {
    if (chosen.every(j => distance[i * n + j] >= spacing)) {
      chosen.push(i);
      if (chosen.length === size) break;
    }
  }
  return chosen;
}

export function topUp(chosen, order, size = SHORTLIST) {
  const seen = new Set(chosen);
  const out = [...chosen];
  for (const i of order) {
    if (out.length >= size) break;
    if (!seen.has(i)) out.push(i);
  }
  return out.slice(0, size);
}

// Local maxima on the k-nearest-neighbour graph, best first.
export function knnMaxima(order, neighbors, k, n) {
  const position = new Int32Array(n);
  order.forEach((voice, rank) => { position[voice] = rank; });
  const out = [];
  for (const voice of order) {
    let peak = true;
    for (let q = 0; q < k && peak; q++) peak = position[voice] < position[neighbors[voice * k + q]];
    if (peak) out.push(voice);
  }
  return out;
}

// One variant by name: "plain", "spacing-<s>" or "knn-<k>".
export function shortlist(name, mean, geometry, medianDistance, size = SHORTLIST, order = ranking(mean)) {
  const n = geometry.n;
  if (mean.length !== n) throw new Error("mean and geometry cover different pools");
  if (name === "plain") return Array.from(order.subarray(0, size));
  const spacing = /^spacing-(\d+(?:\.\d+)?)$/.exec(name);
  if (spacing) return topUp(spaced(order, geometry.distance, n, Number(spacing[1]) * medianDistance, size), order, size);
  const knn = /^knn-(\d+)$/.exec(name);
  if (knn) {
    const k = Math.min(Number(knn[1]), n - 1);
    if (k < 1) throw new Error(`invalid shortlist ${name}`);
    return topUp(knnMaxima(order, geometry.neighbors(k), k, n).slice(0, size), order, size);
  }
  throw new Error(`unknown shortlist ${name}`);
}

// Every ported variant: { plain, "spacing-0.6", "knn-10", "knn-20" }.
export function shortlists(mean, geometry, medianDistance, names = VARIANTS) {
  const order = ranking(mean);
  return Object.fromEntries(names.map(name => [name, shortlist(name, mean, geometry, medianDistance, SHORTLIST, order)]));
}
