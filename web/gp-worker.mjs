// Module worker protocol. Each request has an id and receives { id, revision, result }
// or { id, revision, error }. Revisions are nonnegative integers supplied by the caller.
//
// init: { pcs, n, d, options?, revision? } (revision defaults to 0, empty history)
// comparisons: { revision, comparisons } (complete history, oldest comparison first)
// query: { revision?, query, ...args }; reply reports the revision actually used
//   mean, hyper: no arguments
//   pairVariance: { pairs: [[first, second], ...] }
//   covariance: { index }, row-major result
//   draws: { index, count, seed }, one Float64Array per draw
import { GpModel, GpSpace, makeRng, validateComparisons, validateVoice } from "./gp.mjs";

function validateRevision(revision) {
  if (!Number.isSafeInteger(revision) || revision < 0) throw new RangeError("invalid history revision");
}

function validateIndex(index, n) {
  if (!Array.isArray(index) && !(ArrayBuffer.isView(index) && "length" in index)) {
    throw new TypeError("expected a list of voice indices");
  }
  for (const voice of index) validateVoice(voice, n);
}

function queryModel(model, message, transfer) {
  const { posterior, space } = model;
  switch (message.query) {
    case "mean": {
      const mean = posterior.mean.slice();
      transfer.push(mean.buffer);
      return mean;
    }
    case "hyper":
      return { ...model.hyper };
    case "pairVariance": {
      if (!Array.isArray(message.pairs)) throw new TypeError("expected a list of pairs");
      const first = [];
      const second = [];
      for (const pair of message.pairs) {
        if (!Array.isArray(pair) || pair.length !== 2) throw new TypeError("expected two voice indices");
        validateIndex(pair, space.n);
        first.push(pair[0]);
        second.push(pair[1]);
      }
      const values = posterior.pairVariance(first, second);
      transfer.push(values.buffer);
      return values;
    }
    case "covariance": {
      validateIndex(message.index, space.n);
      const values = posterior.covariance(message.index);
      transfer.push(values.buffer);
      return values;
    }
    case "draws": {
      validateIndex(message.index, space.n);
      if (!Number.isSafeInteger(message.count) || message.count < 0) throw new RangeError("invalid draw count");
      if (typeof message.seed !== "string" && !Number.isFinite(message.seed)) throw new TypeError("invalid draw seed");
      const values = posterior.draws(message.index, message.count, makeRng(message.seed));
      for (const value of values) transfer.push(value.buffer);
      return values;
    }
    default:
      throw new Error(`unknown GP query ${message.query}`);
  }
}

export function createGpMessageHandler(post) {
  let model = null;
  let revision = null;
  return message => {
    const id = message?.id;
    const transfer = [];
    let result;
    try {
      if (message?.type === "init") {
        if (model) throw new Error("GP worker is already initialized");
        const nextRevision = message.revision === undefined ? 0 : message.revision;
        validateRevision(nextRevision);
        const space = new GpSpace(message.pcs, message.n, message.d);
        model = new GpModel(space, { evidence: "ep", ...message.options });
        revision = nextRevision;
        result = { comparisons: 0 };
      } else {
        if (!model) throw new Error("initialize the GP worker first");
        if (message?.type === "comparisons") {
          validateRevision(message.revision);
          if (message.revision < revision) throw new Error("history revision is stale");
          const { comparisons } = message;
          validateComparisons(comparisons, model.space.n);
          const hasPrefix = comparisons.length >= model.T && model.first.every((first, i) => {
            const [a, b, chose] = comparisons[i];
            return a === first && b === model.second[i] && chose === (model.y[i] > 0);
          });
          const sameHistory = hasPrefix && comparisons.length === model.T;
          if (message.revision === revision && !sameHistory) throw new Error("history revision already in use");
          if (!hasPrefix) {
            model = new GpModel(model.space, model.options).restore(comparisons);
          } else if (!sameHistory) {
            if (!model.T) {
              model = new GpModel(model.space, model.options).restore(comparisons);
            } else {
              // Stage the append. Existing posterior columns remain readable because an
              // append only writes unused columns and a refit allocates new storage.
              const next = Object.assign(Object.create(GpModel.prototype), model, {
                first: model.first.slice(), second: model.second.slice(), y: model.y.slice(),
              });
              for (const comparison of comparisons.slice(model.T)) next._append(...comparison);
              model = next;
            }
          }
          revision = message.revision;
          result = { comparisons: model.T };
        } else if (message?.type === "query") {
          if (message.revision !== undefined) {
            validateRevision(message.revision);
            if (message.revision !== revision) throw new Error("query revision is unavailable");
          }
          result = queryModel(model, message, transfer);
        } else {
          throw new Error(`unknown GP request ${message?.type}`);
        }
      }
    } catch (error) {
      post({ id, revision, error: String(error?.message ?? error) });
      return;
    }
    post({ id, revision, result }, transfer);
  };
}

if (typeof WorkerGlobalScope !== "undefined" && globalThis instanceof WorkerGlobalScope) {
  const handle = createGpMessageHandler((reply, transfer) => globalThis.postMessage(reply, transfer));
  globalThis.addEventListener("message", event => handle(event.data));
}
