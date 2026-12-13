import { nextPair } from "./pairs.mjs";

let sequence = 0;
let worker;
try {
  worker = new Worker(new URL("./pair-worker.mjs", import.meta.url), { type: "module" });
} catch {
  // The prototype can also run from a static host without a worker build.
}

export async function selectPair(clips, votes, playlist, seed) {
  const fallback = () => nextPair(clips, votes, playlist, seed);
  if (!worker) return fallback();
  const id = ++sequence;
  const result = await new Promise(resolve => {
    function complete(pair) {
      clearTimeout(timeout);
      worker.removeEventListener("message", receive);
      resolve(pair);
    }
    function receive({ data }) {
      if (data.id === id) complete(data.pair);
    }
    const timeout = setTimeout(() => complete(undefined), 3000);
    worker.addEventListener("message", receive);
    worker.postMessage({ id, request: { clips, votes, playlist, seed } });
  });
  if (result === undefined) return fallback();
  if (result === null) return null;
  const a = clips.find(clip => clip.id === result.a);
  const b = clips.find(clip => clip.id === result.b);
  return a && b ? { a, b } : fallback();
}
