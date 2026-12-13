#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
bindgen=${WASM_BINDGEN:-wasm-bindgen}
cargo build --locked --manifest-path listener-core/Cargo.toml \
  --target wasm32-unknown-unknown --release
"$bindgen" --target web --out-dir web/wasm \
  listener-core/target/wasm32-unknown-unknown/release/listener_core.wasm
