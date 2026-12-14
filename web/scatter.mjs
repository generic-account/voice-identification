// Canvas scatter plot modeled on Speedy Voice Space's main plot: wheel or pinch
// zooms about the cursor, drag pans, double-click resets, ⇄ swaps axes.
// Points are colored by a continuous score; points without one are small gray dots.

const PAD = { l: 56, r: 12, t: 12, b: 40 };
const COLORS = {
  canvas: "#141414", grid: "#2a2a2a", tick: "#8a8a8a", title: "#a0a0a0",
  unscored: "rgba(160,160,160,.55)", selected: "#ffffff", highlight: "#5aa6ff",
};
// Dim to bright blue, matching the page accent at the midpoint.
export const RAMP = [[42, 64, 92], [90, 166, 255], [223, 239, 255]];

export function rampColor(t) {
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(scaled));
  const f = scaled - i;
  const [r, g, b] = RAMP[i].map((c, k) => Math.round(c + (RAMP[i + 1][k] - c) * f));
  return `rgb(${r},${g},${b})`;
}

function niceStep(span, target) {
  const raw = span / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  return (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
}

function formatTick(value, step) {
  const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const text = value.toFixed(Math.min(decimals, 6));
  return text === "-0" ? "0" : text;
}

function zoomAxis([lo, hi], frac, k) {
  const center = lo + (hi - lo) * frac;
  const next = [center - (center - lo) * k, center + (hi - center) * k];
  return next[1] - next[0] < 1e-9 ? [lo, hi] : next;
}

// Home view spans the central 98% of points, so a few outliers don't flatten the rest.
function extent(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const at = q => sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))))];
  const [lo, hi] = sorted.length > 50 ? [at(0.01), at(0.99)] : [sorted[0], sorted.at(-1)];
  const margin = (hi - lo || Math.abs(hi) || 1) * 0.08;
  return [lo - margin, hi + margin];
}

export function createScatter(container, { onSelect } = {}) {
  const wrap = document.createElement("div");
  wrap.className = "scatter";
  const canvas = document.createElement("canvas");
  canvas.setAttribute("role", "img");
  canvas.title = "Scroll to zoom · drag to pan · double-click to reset";
  const swap = document.createElement("button");
  swap.type = "button";
  swap.className = "scatter-swap";
  swap.textContent = "⇄";
  swap.title = "Swap axes";
  swap.setAttribute("aria-label", "Swap axes");
  wrap.append(canvas, swap);
  container.append(wrap);

  let points = [];
  let axes = null;
  let transposed = false;
  let view = null;
  let viewKey = "";
  let selected = null;
  let highlighted = new Set();

  const xOf = point => (transposed ? point.y : point.x);
  const yOf = point => (transposed ? point.x : point.y);
  const xAxis = () => (transposed ? axes.y : axes.x);
  const yAxis = () => (transposed ? axes.x : axes.y);
  const home = () => ({ x: extent(points.map(xOf)), y: extent(points.map(yOf)) });

  function geometry() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    return { w, h, plotW: w - PAD.l - PAD.r, plotH: h - PAD.t - PAD.b };
  }
  function toScreen(point) {
    const { plotW, plotH } = geometry();
    return [
      PAD.l + ((xOf(point) - view.x[0]) / (view.x[1] - view.x[0])) * plotW,
      PAD.t + (1 - (yOf(point) - view.y[0]) / (view.y[1] - view.y[0])) * plotH,
    ];
  }

  function draw() {
    if (!axes || !view) return;
    const ctx = canvas.getContext("2d");
    const dpr = devicePixelRatio || 1;
    const { w, h, plotW, plotH } = geometry();
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const font = getComputedStyle(container).fontFamily;
    const [x0, x1] = view.x;
    const [y0, y1] = view.y;
    const sx = v => PAD.l + ((v - x0) / (x1 - x0)) * plotW;
    const sy = v => PAD.t + (1 - (v - y0) / (y1 - y0)) * plotH;
    const xFormat = xAxis().format ?? formatTick;
    const yFormat = yAxis().format ?? formatTick;

    ctx.fillStyle = COLORS.canvas;
    ctx.fillRect(PAD.l, PAD.t, plotW, plotH);
    ctx.strokeStyle = COLORS.grid;
    ctx.fillStyle = COLORS.tick;
    ctx.font = `12px ${font}`;
    ctx.lineWidth = 1;
    const xStep = niceStep(x1 - x0, Math.max(2, plotW / 90));
    ctx.textAlign = "center";
    for (let v = Math.ceil(x0 / xStep) * xStep; v <= x1 + 1e-9; v += xStep) {
      const X = Math.round(sx(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(X, PAD.t); ctx.lineTo(X, PAD.t + plotH); ctx.stroke();
      ctx.fillText(xFormat(v, xStep), X, PAD.t + plotH + 15);
    }
    const yStep = niceStep(y1 - y0, Math.max(2, plotH / 60));
    ctx.textAlign = "right";
    for (let v = Math.ceil(y0 / yStep) * yStep; v <= y1 + 1e-9; v += yStep) {
      const Y = Math.round(sy(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(PAD.l, Y); ctx.lineTo(PAD.l + plotW, Y); ctx.stroke();
      ctx.fillText(yFormat(v, yStep), PAD.l - 6, Y + 4);
    }
    ctx.fillStyle = COLORS.title;
    ctx.font = `13px ${font}`;
    ctx.textAlign = "center";
    ctx.fillText(xAxis().label, PAD.l + plotW / 2, h - 6);
    ctx.save();
    ctx.translate(14, PAD.t + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yAxis().label, 0, 0);
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.rect(PAD.l, PAD.t, plotW, plotH);
    ctx.clip();
    // Unscored points first, then scored ones in score order, so preferences stay on top.
    const ordered = [...points].sort((a, b) => (a.score ?? -1) - (b.score ?? -1));
    for (const point of ordered) {
      const [X, Y] = [sx(xOf(point)), sy(yOf(point))];
      ctx.beginPath();
      if (point.score === null) {
        ctx.arc(X, Y, 2.5, 0, Math.PI * 2);
        ctx.fillStyle = COLORS.unscored;
      } else {
        ctx.arc(X, Y, 5, 0, Math.PI * 2);
        ctx.fillStyle = rampColor(point.score);
      }
      ctx.fill();
    }
    for (const point of points) {
      const ring = point.id === selected ? COLORS.selected : highlighted.has(point.id) ? COLORS.highlight : null;
      if (!ring) continue;
      ctx.beginPath();
      ctx.arc(sx(xOf(point)), sy(yOf(point)), point.id === selected ? 9 : 7, 0, Math.PI * 2);
      ctx.strokeStyle = ring;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.restore();
  }

  function nearest(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const [mx, my] = [clientX - rect.left, clientY - rect.top];
    let best = null;
    let bestDistance = 12 ** 2;
    for (const point of points) {
      const [X, Y] = toScreen(point);
      const distance = (X - mx) ** 2 + (Y - my) ** 2;
      if (distance < bestDistance) [best, bestDistance] = [point, distance];
    }
    return best;
  }

  function zoomAt(clientX, clientY, k) {
    const rect = canvas.getBoundingClientRect();
    const { plotW, plotH } = geometry();
    const fx = Math.max(0, Math.min(1, (clientX - rect.left - PAD.l) / plotW));
    const fy = Math.max(0, Math.min(1, 1 - (clientY - rect.top - PAD.t) / plotH));
    view = { x: zoomAxis(view.x, fx, k), y: zoomAxis(view.y, fy, k) };
    draw();
  }

  canvas.addEventListener("wheel", event => {
    if (!view) return;
    event.preventDefault();
    zoomAt(event.clientX, event.clientY, Math.exp(event.deltaY * 0.0015));
  }, { passive: false });

  const pointers = new Map();
  let moved = 0;
  let pinch = null;
  canvas.addEventListener("pointerdown", event => {
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    moved = 0;
    pinch = null;
  });
  canvas.addEventListener("pointermove", event => {
    const previous = pointers.get(event.pointerId);
    if (!previous || !view) return;
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const distance = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinch) zoomAt((a.x + b.x) / 2, (a.y + b.y) / 2, pinch / distance);
      pinch = distance;
      moved = Infinity;
      return;
    }
    const dx = event.clientX - previous.x;
    const dy = event.clientY - previous.y;
    moved += Math.abs(dx) + Math.abs(dy);
    const { plotW, plotH } = geometry();
    const spanX = view.x[1] - view.x[0];
    const spanY = view.y[1] - view.y[0];
    view = {
      x: [view.x[0] - (dx / plotW) * spanX, view.x[1] - (dx / plotW) * spanX],
      y: [view.y[0] + (dy / plotH) * spanY, view.y[1] + (dy / plotH) * spanY],
    };
    draw();
  });
  function release(event) {
    if (!pointers.has(event.pointerId)) return;
    pointers.delete(event.pointerId);
    pinch = null;
    if (event.type === "pointerup" && pointers.size === 0 && moved < 4) {
      const point = nearest(event.clientX, event.clientY);
      if (point) onSelect?.(point.id);
    }
  }
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("dblclick", () => {
    if (!points.length) return;
    view = home();
    draw();
  });
  swap.addEventListener("click", () => {
    transposed = !transposed;
    if (view) view = { x: view.y, y: view.x };
    draw();
  });
  // Keep the plotting area square: height follows width.
  new ResizeObserver(() => {
    const height = Math.round(wrap.clientWidth - PAD.l - PAD.r + PAD.t + PAD.b);
    if (canvas.style.height !== `${height}px`) canvas.style.height = `${height}px`;
    draw();
  }).observe(wrap);

  return {
    // Keeps the current zoom unless the axes change.
    update(nextPoints, nextAxes) {
      points = nextPoints;
      axes = nextAxes;
      const key = `${nextAxes.x.id}|${nextAxes.y.id}`;
      if (!view || key !== viewKey) {
        viewKey = key;
        transposed = false;
        view = points.length ? home() : null;
      }
      canvas.setAttribute("aria-label", `${nextAxes.y.label} against ${nextAxes.x.label}, ${points.length} voices`);
      draw();
    },
    select(id, neighbors = []) {
      selected = id;
      highlighted = new Set(neighbors);
      draw();
    },
  };
}
