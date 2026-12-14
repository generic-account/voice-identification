// Nearest voices in the explorer: on the two visible axes, or over every axis of a group
// (all PCA components, or all components of one speaker embedding).

export const visibleAxes = "axes";

// The distance choices the explorer data supports, in axis order. Group choices hold the
// column indices of their axes.
export function neighborChoices(axes) {
  const groups = new Map();
  axes.forEach((axis, index) => {
    if (axis.group !== "PCA" && !axis.embedding) return;
    if (!groups.has(axis.group)) groups.set(axis.group, { axis, indices: [] });
    groups.get(axis.group).indices.push(index);
  });
  const choices = [{
    value: visibleAxes, label: "These two axes", heading: "Nearest on these axes",
    note: "Distance in standard deviations on the visible axes", indices: null,
  }];
  for (const [group, { axis, indices }] of groups) {
    const label = axis.embedding ? `${axis.embedding} embedding (${indices.length})` : `PCA (all ${indices.length})`;
    choices.push({
      value: `group:${group}`, label, heading: `Nearest by ${label}`, indices,
      note: axis.embedding
        ? `Euclidean distance over the ${indices.length} standardized ${axis.embedding} embedding components`
        : `Euclidean distance over the ${indices.length} PCA components`,
    });
  }
  return choices;
}

// Rows are { id, coords }. With `standardize`, each coordinate is divided by its spread across
// the rows first. Returns up to `count` { id, distance } entries, closest first; ties keep row
// order. The origin must be among the rows.
export function nearest(rows, id, count, { standardize = false } = {}) {
  const origin = rows.find(row => row.id === id);
  if (!origin) return [];
  const scale = origin.coords.map((_, k) => {
    if (!standardize) return 1;
    const mean = rows.reduce((sum, row) => sum + row.coords[k], 0) / rows.length;
    return Math.sqrt(rows.reduce((sum, row) => sum + (row.coords[k] - mean) ** 2, 0) / rows.length) || 1;
  });
  return rows.filter(row => row.id !== id)
    .map(row => ({
      id: row.id,
      distance: Math.sqrt(row.coords.reduce((sum, value, k) => sum + ((value - origin.coords[k]) / scale[k]) ** 2, 0)),
    }))
    .sort((a, b) => a.distance - b.distance)
    .slice(0, count);
}

// Rows for a group choice: voices with a complete set of that group's values for the passage.
export function groupRows(voices, passage, indices) {
  const rows = [];
  for (const voice of voices) {
    const values = voice.values?.[passage];
    if (!values) continue;
    const coords = indices.map(index => values[index]);
    if (coords.some(value => value === null || value === undefined)) continue;
    rows.push({ id: voice.id, coords });
  }
  return rows;
}
