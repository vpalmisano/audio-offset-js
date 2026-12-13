/**
 * Loader for the Rust/WASM core (rust/ -> src/wasm/, built by scripts/build-wasm.mjs).
 * The .wasm binary is inlined, so no extra file needs to be served or resolved by a bundler.
 */
import init, * as core from './wasm/pkg/core.js';
import { wasmBase64 } from './wasm/bytes.js';

export type WasmSource = BufferSource | WebAssembly.Module | URL | string | Response | Promise<Response>;

let ready: Promise<void> | null = null;
let initialized = false;

function decodeBase64(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/**
 * Compile and instantiate the WASM core. Safe to call repeatedly; resolves once ready.
 * By default the inlined binary is used. Pass `source` to load it from elsewhere
 * (e.g. a precompiled `WebAssembly.Module` shared with a worker).
 */
export function initWasm(source?: WasmSource): Promise<void> {
  if (!ready) {
    ready = init({ module_or_path: source ?? decodeBase64(wasmBase64) }).then(
      () => {
        initialized = true;
      },
      (err: unknown) => {
        ready = null; // allow retry
        throw err;
      },
    );
  }
  return ready;
}

/** True once `initWasm()` has resolved. */
export function isWasmReady(): boolean {
  return initialized;
}

/** The initialised WASM exports. Throws if `initWasm()` has not completed. */
export function wasm(): typeof core {
  if (!initialized) {
    throw new Error('audio-offset-js: WASM core not initialised. Call `await initWasm()` first.');
  }
  return core;
}
