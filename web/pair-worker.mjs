const core = import("./wasm/listener_core.js")
  .then(async module => {
    await module.default();
    return module;
  })
  .catch(() => null);

self.addEventListener("message", async ({ data: { id, request } }) => {
  try {
    const wasm = await core;
    const pair = wasm ? JSON.parse(wasm.select_pair_json(JSON.stringify(request))) : undefined;
    self.postMessage({ id, pair });
  } catch {
    self.postMessage({ id });
  }
});
