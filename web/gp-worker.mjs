// Module worker protocol. Each request has an id and receives { id, revision, result }
// or { id, revision, error }. Revisions are nonnegative integers supplied by the caller.
//
// init: { pcs, n, d, options?, strategy?, revision? } (revision defaults to 0, empty history).
//   strategy: a pair-picking config (web/acquire.mjs parseStrategy: Python's Strategy fields,
//   or a FINALISTS name). Its model_options seed the model options; `options` override them.
// comparisons: { revision, comparisons } (complete history, oldest comparison first)
// query: { revision?, query, ...args }; reply reports the revision actually used
//   mean, hyper: no arguments
//   pairVariance: { pairs: [[first, second], ...] }
//   covariance: { index }, row-major result
//   draws: { index, count, seed }, one Float64Array per draw
//   nextPair: { seed, history?, trial? } -> { pair: [first, second], rule, via }, or null when
//     every pair has been asked. history: every presented pair [[first, second], ...], oldest
//     first, including pairs answered Both, Neither or Skip (default: the model's
//     comparisons); trial defaults to its length. Each call draws from makeRng(seed), so a
//     caller that derives the seed from the session seed and trial gets the same pair on resume.
//   shortlist: { names? } -> { plain, "spacing-0.6", "knn-10", "knn-20" } (voice indices)
// The posterior covariance behind nextPair is built once per model revision, and the prior
// Cholesky factor once per kernel setting.
import { PosteriorView, RootCache, choosePair, parseStrategy, randomSource } from "./acquire.mjs";
import { PoolGeometry } from "./geometry.mjs";
import { GpModel, GpSpace, makeRng, validateComparisons, validateVoice } from "./gp.mjs";
import { VARIANTS, shortlists } from "./shortlist.mjs";

function validateRevision(revision) {
  if (!Number.isSafeInteger(revision) || revision < 0) throw new RangeError("invalid history revision");
}

function validateIndex(index, n) {
  if (!Array.isArray(index) && !(ArrayBuffer.isView(index) && "length" in index)) {
    throw new TypeError("expected a list of voice indices");
  }
  for (const voice of index) validateVoice(voice, n);
}

function validateHistory(history, n) {
  if (!Array.isArray(history)) throw new TypeError("history must be a list of pairs");
  for (const pair of history) {
    if (!Array.isArray(pair) || pair.length !== 2) throw new TypeError("expected two voice indices");
    validateIndex(pair, n);
    if (pair[0] === pair[1]) throw new Error("a history pair needs two different voices");
  }
}

function queryModel(model, message, transfer, rules) {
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
    case "nextPair": {
      if (!rules.strategy) throw new Error("initialize the GP worker with a strategy first");
      if (typeof message.seed !== "string" && !Number.isFinite(message.seed)) throw new TypeError("invalid pair seed");
      const history = message.history ?? model.first.map((first, i) => [first, model.second[i]]);
      validateHistory(history, space.n);
      const trial = message.trial ?? history.length;
      if (!Number.isSafeInteger(trial) || trial < 0) throw new RangeError("invalid trial");
      const view = rules.view(model);
      return choosePair({
        strategy: rules.strategy, view, history, trial, geometry: rules.geometry,
        random: randomSource(view, makeRng(message.seed)),
      });
    }
    case "shortlist": {
      const names = message.names ?? VARIANTS;
      if (!Array.isArray(names) || !names.every(name => VARIANTS.includes(name))) {
        throw new Error(`shortlists are ${VARIANTS.join(", ")}`);
      }
      return shortlists(posterior.mean, rules.geometry, space.medianDistance, names);
    }
    default:
      throw new Error(`unknown GP query ${message.query}`);
  }
}

export function createGpMessageHandler(post) {
  let model = null;
  let revision = null;
  // Pair-picking state: the strategy, the pool geometry, and caches tied to the model.
  const roots = new RootCache();
  let viewed = null;
  let view = null;
  const rules = {
    strategy: null,
    geometry: null,
    // One view (and covariance) per posterior: a new posterior means a new revision's state.
    view(current) {
      if (viewed !== current.posterior) {
        view = new PosteriorView(current, roots);
        viewed = current.posterior;
      }
      return view;
    },
  };
  return message => {
    const id = message?.id;
    const transfer = [];
    let result;
    try {
      if (message?.type === "init") {
        if (model) throw new Error("GP worker is already initialized");
        const nextRevision = message.revision === undefined ? 0 : message.revision;
        validateRevision(nextRevision);
        const strategy = message.strategy === undefined ? null : parseStrategy(message.strategy);
        const space = new GpSpace(message.pcs, message.n, message.d);
        model = new GpModel(space, { evidence: "ep", ...strategy?.modelOptions, ...message.options });
        rules.strategy = strategy;
        rules.geometry = new PoolGeometry(message.pcs, space.n, space.d);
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
          result = queryModel(model, message, transfer, rules);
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
