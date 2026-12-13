# audio-offset-js

[Demo](https://vpalmisano.github.io/audio-offset-js/)

Find the time offset (desync) between two recordings of the same audio, **in the browser**.

A port of [BBC audio-offset-finder](https://github.com/bbc/audio-offset-finder). Both tracks are decoded and resampled to 8 kHz with Web Audio. Everything else runs in Rust compiled to WebAssembly: downmixing, MFCC extraction, FFT cross-correlation and peak scoring. The results match the Python package. Tests use fixtures it generated.

The WASM binary (~140 KiB gzipped) is inlined in the bundle. It works in browsers, Web Workers, Node and any bundler. The browser needs WebAssembly reference types (Chrome 96+, Firefox 79+, Safari 15+).

## Usage

```sh
npm install @vpalmisano/audio-offset-js
```

```ts
import { findOffsetBetweenFiles } from '@vpalmisano/audio-offset-js';

// Blob, File, ArrayBuffer, TypedArray, AudioBuffer or URL, in any format the browser can decode
const { timeOffset, standardScore } = await findOffsetBetweenFiles(reference, comparison, {
  trim: 60, // optional: only analyse the first 60 s
});
```

- **`timeOffset`** (seconds): the comparison track starts this far into the reference track. `+0.8` means the comparison is missing its first 0.8 s. `-1.5` means it has 1.5 s of extra lead-in. To align the tracks, play the comparison at `t = timeOffset` on the reference timeline.
- **`standardScore`**: the z-score of the correlation peak. Clear matches usually score well above 10. Values around 3–5 suggest the tracks may not contain the same audio.

The result also includes `frameOffset`, `correlation`, `timeScale` and the search bounds `earliestFrameOffset` and `latestFrameOffset`. The bounds are measured in frames: multiply them by `timeScale` to get seconds.

## API

| Function | Description |
|---|---|
| `findOffsetBetweenFiles(ref, cmp, opts?)` | Decode both files and find the offset. Main thread only. |
| `decodeAudio(source, { sampleRate, trim? })` | Decode to a mono `Float32Array` in the int16 range. Main thread only. |
| `findOffsetBetweenBuffers(a, b, sampleRate, opts?)` | Find the offset between two mono PCM arrays. Works anywhere. |
| `findOffsetBetweenBuffersSync(a, b, sampleRate, opts?)` | Synchronous version. Call `await initWasm()` first. |
| `initWasm(source?)` | Pre-load the WASM. Can take a `WebAssembly.Module`, bytes or a URL. Safe to call more than once. |
| `mfcc`, `standardizeColumns`, `crossCorrelation` | Low-level synchronous building blocks. Call `initWasm()` first. |
| `InsufficientAudioError` | Thrown when the audio is too short to analyse. |

Options, with defaults:

| Option | Default | Description |
|---|---|---|
| `sampleRate` | `8000` | Sample rate to decode at (file API only). |
| `trim` | none | Seconds of audio to analyse (file API only). |
| `fetchInit` | none | `RequestInit` used when a source is fetched from a URL (file API only). |
| `hopLength` | `128` | Samples between MFCC frames. |
| `winLength` | `256` | MFCC window length. |
| `nfft` | `512` | FFT size. |
| `maxFrames` | `2000` | Maximum number of frames correlated. `Infinity` removes the cap. |

### Long files: use a Web Worker

Two one-hour tracks take about 2.7 s to analyse. Browsers don't offer `OfflineAudioContext` in workers, so decode on the main thread and analyse in a worker:

```ts
// main.ts
import { decodeAudio } from '@vpalmisano/audio-offset-js';
const [a, b] = await Promise.all([decodeAudio(f1, { sampleRate: 8000 }), decodeAudio(f2, { sampleRate: 8000 })]);
const worker = new Worker(new URL('./offset.worker.ts', import.meta.url), { type: 'module' });
worker.postMessage({ a, b }, [a.buffer, b.buffer]);
worker.onmessage = (e) => console.log(e.data.timeOffset);

// offset.worker.ts
import { findOffsetBetweenBuffers } from '@vpalmisano/audio-offset-js';
self.onmessage = async (e) => self.postMessage(await findOffsetBetweenBuffers(e.data.a, e.data.b, 8000));
```

## Differences from the Python version

- Decoding and resampling use the browser instead of ffmpeg. The tiny sample differences this causes don't change the result, which is accurate to one frame (16 ms at the defaults).
- If an MFCC coefficient stays constant over a whole track, it is set to zero. NumPy would produce NaN.
- `findOffsetBetweenFiles` respects `maxFrames`. The Python version ignores it.

## Development

You need Node and Rust with the wasm32 target (`rustup target add wasm32-unknown-unknown`).

```sh
npm install
npm test            # build the WASM, then run the JS parity tests and the Rust unit tests
npm run build       # build dist/
npm run fixtures    # regenerate test fixtures (needs uv)
npx serve .         # visit the demo at: http://localhost:3000/
```

Source layout: `rust/src/` holds the MFCC, cross-correlation and offset code plus the wasm-bindgen API. `src/` holds the TypeScript API, the Web Audio decoder and the WASM loader.

## License

Apache-2.0. Derived from BBC audio-offset-finder; see [NOTICE](./NOTICE).
