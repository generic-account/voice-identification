// Module worker protocol. Each request has an id and receives { id, revision, result }
// or { id, revision, error }. Revisions are nonnegative integers supplied by the caller.
//
// init: { pcs, n, d, raw?, rawNames?, options?, strategy?, revision? } (revision defaults to 0, empty history).
//   strategy: a pair-picking config (web/acquire.mjs parseStrategy: Python's Strategy fields,
//   or a FINALISTS name). Its model_options seed the model options; `options` override them.
// comparisons: { revision, comparisons } (complete history, oldest comparison first)
//   A refit scores its prefix in a second worker. The revision advances after all
//   its comparisons apply, waiting only at scheduled application counts if necessary.
// query: { revision?, query, ...args }; reply reports the revision actually used
//   mean, hyper, refits: no arguments (refits returns [{ refitAt, appliedAt }, ...])
//   pairVariance: { pairs: [[first, second], ...] }
//   covariance: { index }, row-major result
//   draws: { index, count, seed }, one Float64Array per draw
//   nextPair: { seed, history?, trial?, blocked?, rejected? } -> { pair: [first, second], rule, via }, or null when
//     every pair has been asked. history: every presented pair [[first, second], ...], oldest
//     first, including pairs answered Both, Neither or Skip (default: the model's
//     comparisons); trial defaults to its length. Each call draws from makeRng(seed), so a
//     caller that derives the seed from the session seed and trial gets the same pair on resume.
//     blocked: voice indices; rejected: unplayable pairs. Neither registers exposures.
//   shortlist: { names? } -> { plain, "spacing-0.6", "knn-10", "knn-20" } (voice indices)
// The posterior covariance behind nextPair is built once per model revision, and the prior
// Cholesky factor once per kernel setting.
import { History, PosteriorView, RootCache, choosePair, parseStrategy, randomSource } from "./acquire.mjs";
import { PoolGeometry } from "./geometry.mjs";
import { GpClient } from "./gp-client.mjs";
import { GpModel, GpSpace, makeRng, validateComparisons, validateVoice } from "./gp.mjs";
import { VARIANTS, shortlists } from "./shortlist.mjs";

// 18 comparisons allow 144–270 s at the owner's 8–15 s pace. The real-pool
// T=400 refit took 46 s here, and previous T=400 measurements reached 130 s.
export const DEFAULT_REFIT_LAG = 18;

class RefitClient extends GpClient {
  async select(comparisons, searchState) {
    return (await this._send("selectRefit", { comparisons, searchState })).result;
  }
}

// Score a prefix in this worker (slower for the listener: it blocks pair queries).
export function selectRefitHere(inputs, comparisons, searchState) {
  const model = new GpModel(new GpSpace(inputs.pcs, inputs.n, inputs.d, inputs), inputs.options);
  for (const comparison of comparisons) model._record(...comparison);
  return model._selectRefit(searchState);
}

// Refit searches run in a nested worker. If it cannot start or fails, retry once with a new
// one, then score in this worker for the rest of the session so the model keeps refitting.
function createWorkerRefitter(inputs) {
  let client;
  let ready;
  let failures = 0;
  const drop = error => {
    failures += 1;
    client?.close();
    client = null;
    if (failures === 2) console.warn("GP refit worker failed; scoring refits in the model worker.", error);
  };
  return {
    async select(comparisons, searchState) {
      if (failures >= 2 || typeof Worker === "undefined") return selectRefitHere(inputs, comparisons, searchState);
      try {
        if (!client || client.failure) {
          client = new RefitClient(new Worker(new URL("./gp-refit-worker.mjs", import.meta.url), { type: "module" }));
          ready = client.init(inputs);
        }
        await ready;
        return await client.select(comparisons, searchState);
      } catch (error) {
        drop(error);
        return this.select(comparisons, searchState);
      }
    },
    close() { client?.close(); },
  };
}

// Start scoring now, but only ask for the result once it is due. A failed
// request is eligible for retry if the caller retries the comparison revision.
function startRefit(refitter, comparisons, previous) {
  let result;
  const getResult = () => {
    if (!result) {
      result = Promise.resolve().then(async () => {
        // A learned mix uses the preceding search even if its application is still pending.
        const state = (await previous?.())?.searchState;
        const selection = await refitter.select(comparisons, state);
        previous = null;
        return selection;
      }).catch(error => {
        result = null;
        throw error;
      });
    }
    return result;
  };
  getResult().catch(() => {});
  return getResult;
}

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
    case "refits":
      return model.refitApplications.map(application => ({ ...application }));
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
      const blocked = message.blocked ?? [];
      const rejected = message.rejected ?? [];
      validateIndex(blocked, space.n);
      validateHistory(rejected, space.n);
      const asked = new History(space.n, history);
      for (const voice of blocked) asked.block(voice);
      for (const [a, b] of rejected) asked.exclude(a, b);
      if (asked.exhausted) return null;
      const view = rules.view(model);
      return choosePair({
        strategy: rules.strategy, view, history: asked, trial, geometry: rules.geometry,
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

export function createGpMessageHandler(post, createRefitter = createWorkerRefitter) {
  let model = null;
  let revision = null;
  let pool = null;
  let refitter = null;
  let queue = Promise.resolve();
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
  async function handle(message) {
    const id = message?.id;
    const transfer = [];
    let result;
    try {
      if (message?.type === "init") {
        if (model) throw new Error("GP worker is already initialized");
        const nextRevision = message.revision === undefined ? 0 : message.revision;
        validateRevision(nextRevision);
        const strategy = message.strategy === undefined ? null : parseStrategy(message.strategy);
        const { pcs, n, d } = message;
        const options = { evidence: "ep", ...strategy?.modelOptions, ...message.options };
        const rawInputs = options.inputs === "pc10+raw" ? { raw: message.raw, rawNames: message.rawNames } : {};
        const space = new GpSpace(pcs, n, d, rawInputs);
        const defaultLag = options.lapse === "fit" || options.retryUnconverged ? 0 : DEFAULT_REFIT_LAG;
        const { refit_lag = defaultLag, refitLag = refit_lag } = options;
        const next = new GpModel(space, { ...options, refitLag });
        const geometry = new PoolGeometry(pcs, space.n, space.d);
        pool = { pcs, n, d, ...rawInputs, options: next.options };
        refitter = createRefitter(pool);
        model = next;
        rules.strategy = strategy;
        rules.geometry = geometry;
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
          if (!sameHistory) {
            // Stage the append. Shared KA columns used by the old posterior
            // stay readable: appends use spare columns and refits allocate.
            const next = hasPrefix ? Object.assign(Object.create(GpModel.prototype), model, {
              first: model.first.slice(), second: model.second.slice(), y: model.y.slice(),
              _pendingRefits: model._pendingRefits.slice(), refitApplications: model.refitApplications.slice(),
            }) : new GpModel(model.space, model.options);
            const nextRefitter = hasPrefix ? refitter : createRefitter(pool);
            try {
              if (!next.T && !next.options.refitLag && !next.options.learnMix) {
                // Without a lag, only the last scheduled refit affects the restored state.
                next.restore(comparisons);
              }
              // A fresh history skips refits that a later lagged application supersedes. With
              // learn_mix each search warm-starts from the previous one, so the model has to run
              // them all in order (_recordLagPrefix does nothing then) and restores take longer.
              if (!next.T) next._recordLagPrefix(comparisons, at => startRefit(nextRefitter, comparisons.slice(0, at)));
              for (let i = next.T; i < comparisons.length; i++) {
                const wait = next._append(...comparisons[i], previous => startRefit(nextRefitter, comparisons.slice(0, i + 1), previous));
                if (wait) await wait;
              }
            } catch (error) {
              if (!hasPrefix) nextRefitter.close();
              throw error;
            }
            if (!hasPrefix) refitter.close();
            refitter = nextRefitter;
            model = next;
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
  }
  // Keep revisions and queries in request order even if a revision has to
  // await a result at its application count.
  // A throwing post (e.g. a clone error) must not stall every later request.
  return message => {
    const handled = queue.then(() => handle(message));
    queue = handled.catch(() => {});
    return handled;
  };
}

if (typeof WorkerGlobalScope !== "undefined" && globalThis instanceof WorkerGlobalScope) {
  const handle = createGpMessageHandler((reply, transfer) => globalThis.postMessage(reply, transfer));
  globalThis.addEventListener("message", event => handle(event.data));
}
