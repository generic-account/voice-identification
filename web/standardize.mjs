// Population standard deviation, after centering, as in bench/voices.py.
export function standardize(values, n, d) {
  const out = new Float64Array(values.length);
  for (let k = 0; k < d; k++) {
    let mean = 0;
    for (let i = k; i < values.length; i += d) mean += values[i];
    mean /= n;
    let centeredMean = 0;
    for (let i = k; i < values.length; i += d) {
      out[i] = values[i] - mean;
      centeredMean += out[i];
    }
    centeredMean /= n;
    let variance = 0;
    for (let i = k; i < values.length; i += d) variance += (out[i] - centeredMean) ** 2;
    const spread = Math.sqrt(variance / n) || 1;
    for (let i = k; i < values.length; i += d) out[i] /= spread;
  }
  return out;
}
