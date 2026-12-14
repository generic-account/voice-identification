// Promise-based GP worker client. Successful requests resolve to { revision, result };
// callers can compare revision with the latest history they have sent.
export class GpClient {
  constructor(worker = new Worker(new URL("./gp-worker.mjs", import.meta.url), { type: "module" })) {
    this.worker = worker;
    this.pending = new Map();
    this.nextId = 0;
    this.failure = null;
    this.onMessage = ({ data }) => {
      const request = this.pending.get(data.id);
      if (!request) return;
      this.pending.delete(data.id);
      const { revision, result, error } = data;
      if (error !== undefined) request.reject(Object.assign(new Error(error), { revision }));
      else request.resolve({ revision, result });
    };
    this.onError = event => this._stop(new Error(event.message || "GP worker failed"));
    worker.addEventListener("message", this.onMessage);
    worker.addEventListener("error", this.onError);
    worker.addEventListener("messageerror", this.onError);
  }

  _send(type, fields) {
    if (this.failure) return Promise.reject(this.failure);
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      try {
        this.worker.postMessage({ ...fields, type, id });
      } catch (error) {
        this.pending.delete(id);
        reject(error);
      }
    });
  }

  init(inputs, revision = 0) {
    return this._send("init", { ...inputs, revision });
  }

  // Resolves once the revision is queryable. At a refit's application count,
  // this can wait for the background search to finish.
  comparisons(comparisons, revision) {
    return this._send("comparisons", { comparisons, revision });
  }

  mean(revision) {
    return this._send("query", { query: "mean", revision });
  }

  pairVariance(pairs, revision) {
    return this._send("query", { query: "pairVariance", pairs, revision });
  }

  covariance(index, revision) {
    return this._send("query", { query: "covariance", index, revision });
  }

  draws(index, count, seed, revision) {
    return this._send("query", { query: "draws", index, count, seed, revision });
  }

  hyper(revision) {
    return this._send("query", { query: "hyper", revision });
  }

  refits(revision) {
    return this._send("query", { query: "refits", revision });
  }

  // The strategy's next pair: { pair, rule, via }. history: presented pairs (default: the
  // model's comparisons). blocked lists voice indices; rejected lists unplayable pairs. Derive `seed` from the session seed and trial for reproducible resumes.
  nextPair(seed, history, revision, { blocked, rejected, trial } = {}) {
    return this._send("query", { query: "nextPair", seed, history, revision, blocked, rejected, trial });
  }

  // Shortlists of voice indices by variant name (default: every ported variant).
  shortlist(revision, names) {
    return this._send("query", { query: "shortlist", names, revision });
  }

  _stop(error) {
    if (this.failure) return;
    this.failure = error;
    const { worker } = this;
    worker.removeEventListener("message", this.onMessage);
    worker.removeEventListener("error", this.onError);
    worker.removeEventListener("messageerror", this.onError);
    worker.terminate();
    for (const { reject } of this.pending.values()) reject(error);
    this.pending.clear();
  }

  close() {
    this._stop(new Error("GP worker closed"));
  }
}
