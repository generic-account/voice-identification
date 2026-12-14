// Pool geometry shared by the pair rules (modes) and the shortlists: distances between voices
// in component space, their median, and nearest-neighbour lists. Mirrors `pc_distance` in
// bench/run.py and `Selector.distance` in bench/strategies.py, which use the components as
// given (not centered, unlike the kernel's median distance in GpSpace).
//
// Distances are sqrt(max(|xi|² + |xj|² − 2 xi·xj, 0)). Squared norms use numpy's pairwise
// summation, so they match Python bit for bit. Python takes xi·xj from BLAS, whose summation
// order is not reproducible here, so a distance can differ from Python's by an ulp or so.

// numpy's pairwise_sum for one contiguous row (blocks of 8 accumulators up to 128 values).
function numpySum(values, start, length) {
  if (length < 8) {
    let s = 0;
    for (let i = 0; i < length; i++) s += values[start + i];
    return s;
  }
  if (length <= 128) {
    const r = new Float64Array(8);
    for (let j = 0; j < 8; j++) r[j] = values[start + j];
    let i = 8;
    for (; i < length - (length % 8); i += 8) {
      for (let j = 0; j < 8; j++) r[j] += values[start + i + j];
    }
    let s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < length; i++) s += values[start + i];
    return s;
  }
  let half = length >> 1;
  half -= half % 8;
  return numpySum(values, start, half) + numpySum(values, start + half, length - half);
}

// Median of a Float64Array (sorted copy), as np.median.
export function median(values) {
  const sorted = Float64Array.from(values).sort();
  const half = sorted.length >> 1;
  return sorted.length % 2 ? sorted[half] : (sorted[half - 1] + sorted[half]) / 2;
}

export class PoolGeometry {
  // pcs: row-major Float64Array (n × d) or an array of rows.
  constructor(pcs, n = pcs.length, d = undefined) {
    if (!(pcs instanceof Float64Array)) {
      if (!Array.isArray(pcs) || !pcs.length) throw new TypeError("invalid component rows");
      n = pcs.length;
      d = pcs[0].length;
      const flat = new Float64Array(n * d);
      pcs.forEach((row, i) => flat.set(row, i * d));
      pcs = flat;
    }
    if (!Number.isSafeInteger(n) || !Number.isSafeInteger(d) || n < 2 || d < 1 || pcs.length !== n * d) {
      throw new Error("need at least two voices and one component");
    }
    this.n = n;
    this.d = d;
    this.points = pcs;
    const squares = new Float64Array(d);
    const squared = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < d; k++) squares[k] = pcs[i * d + k] * pcs[i * d + k];
      squared[i] = numpySum(squares, 0, d);
    }
    const distance = new Float64Array(n * n);
    const upper = new Float64Array(n * (n - 1) / 2);
    let at = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        let dot = 0;
        for (let k = 0; k < d; k++) dot += pcs[i * d + k] * pcs[j * d + k];
        const value = Math.sqrt(Math.max(squared[i] + squared[j] - 2 * dot, 0));
        distance[i * n + j] = distance[j * n + i] = value;
        upper[at++] = value;
      }
      // The diagonal keeps numpy's rounding too (usually 0, sometimes a tiny positive value).
      let dot = 0;
      for (let k = 0; k < d; k++) dot += pcs[i * d + k] * pcs[i * d + k];
      distance[i * n + i] = Math.sqrt(Math.max(squared[i] + squared[i] - 2 * dot, 0));
    }
    this.distance = distance;
    this.median = median(upper);   // Selector.distance()[1]
    this._neighbors = null;
  }

  // The `k` nearest other voices of every voice, row-major n × k: the first k of a stable
  // argsort of each distance row with the voice itself last (bench/run.py setup, `neighbors`).
  // Kept by insertion into a sorted list of k, so equal distances keep index order.
  neighbors(k) {
    const { n, distance } = this;
    const width = Math.min(k, n - 1);
    if (!this._neighbors || this._neighbors.width < width) {
      const out = new Int32Array(n * width);
      const best = new Float64Array(width);
      const index = new Int32Array(width);
      for (let i = 0; i < n; i++) {
        const row = i * n;
        let size = 0;
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const value = distance[row + j];
          if (size === width && !(value < best[width - 1])) continue;
          let at = size < width ? size++ : width - 1;
          while (at > 0 && value < best[at - 1]) {
            best[at] = best[at - 1];
            index[at] = index[at - 1];
            at -= 1;
          }
          best[at] = value;
          index[at] = j;
        }
        out.set(index, i * width);
      }
      this._neighbors = { width, list: out };
    }
    const { width: stored, list } = this._neighbors;
    if (stored === width) return list;
    const out = new Int32Array(n * width);
    for (let i = 0; i < n; i++) out.set(list.subarray(i * stored, i * stored + width), i * width);
    return out;
  }
}
