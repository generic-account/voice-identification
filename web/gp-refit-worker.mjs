// Private worker for GP refit searches. It owns the pool and rebuilds the
// comparison prefix for each search independently of the serving posterior.
import { GpModel, GpSpace } from "./gp.mjs";

export function createRefitMessageHandler(post) {
  let space;
  let options;
  return ({ id, type, pcs, n, d, raw, rawNames, options: initOptions, comparisons, searchState }) => {
    try {
      let result;
      if (type === "init") {
        space = new GpSpace(pcs, n, d, { raw, rawNames });
        options = initOptions;
      } else if (type === "selectRefit") {
        const model = new GpModel(space, options);
        for (const comparison of comparisons) model._record(...comparison);
        result = model._selectRefit(searchState);
      } else {
        throw new Error(`unknown GP refit request ${type}`);
      }
      post({ id, result });
    } catch (error) {
      post({ id, error: String(error?.message ?? error) });
    }
  };
}

if (typeof WorkerGlobalScope !== "undefined" && globalThis instanceof WorkerGlobalScope) {
  const handle = createRefitMessageHandler(reply => globalThis.postMessage(reply));
  globalThis.addEventListener("message", event => handle(event.data));
}
