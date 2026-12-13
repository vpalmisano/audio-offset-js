/**
 * Port of `find_offset_between_buffers` from BBC audio-offset-finder (Apache-2.0):
 * https://github.com/bbc/audio-offset-finder/blob/master/audio_offset_finder/audio_offset_finder.py
 *
 * MFCC extraction, standardisation, cross-correlation and result scoring run in Rust/WASM.
 */
import { initWasm, wasm } from './wasm.js';

export class InsufficientAudioError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'InsufficientAudioError';
  }
}

export interface OffsetOptions {
  /** Samples to skip between MFCC frames. Default 128. */
  hopLength?: number;
  /** Window length used for the MFCC frames. Default 256. */
  winLength?: number;
  /** FFT size used for the MFCC frames. Default 512. */
  nfft?: number;
  /** Upper bound on the number of frames correlated. Default 2000. Pass `Infinity` for no cap. */
  maxFrames?: number;
}

export interface OffsetResult {
  /** Offset of track 2 relative to track 1, in seconds: the start of track 2 is found at this time in track 1. */
  timeOffset: number;
  /** Same offset measured in MFCC frames. */
  frameOffset: number;
  /** Standard score (z-score) of the correlation peak. Higher = more confident. */
  standardScore: number;
  /** Cross-correlation curve (same index layout as the Python implementation). */
  correlation: Float64Array;
  /** Seconds per frame (hopLength / sampleRate). */
  timeScale: number;
  /** Earliest frame offset searched (always <= 0). */
  earliestFrameOffset: number;
  /** Latest frame offset searched (always > 0). */
  latestFrameOffset: number;
}

function toFloat32(b: ArrayLike<number>): Float32Array {
  return b instanceof Float32Array ? b : Float32Array.from(b);
}

interface WasmOffsetResult {
  correlation(): Float64Array;
  timeOffset: number;
  frameOffset: number;
  standardScore: number;
  timeScale: number;
  earliestFrameOffset: number;
  latestFrameOffset: number;
  free(): void;
}

/** Packed planar audio prepared by the Web Audio decoder. */
export interface PlanarAudio {
  samples: Float32Array;
  channels: number;
  length: number;
}

function readOffsetResult(result: WasmOffsetResult): OffsetResult {
  try {
    return {
      timeOffset: result.timeOffset,
      frameOffset: result.frameOffset,
      standardScore: result.standardScore,
      correlation: result.correlation(),
      timeScale: result.timeScale,
      earliestFrameOffset: result.earliestFrameOffset,
      latestFrameOffset: result.latestFrameOffset,
    };
  } finally {
    result.free();
  }
}

function translateWasmError(error: unknown): never {
  if (error instanceof Error && error.message.includes('Not enough audio to analyse')) {
    throw new InsufficientAudioError(error.message);
  }
  throw error;
}

/** Largest value a wasm32 `usize` can hold; used as "no cap". */
const USIZE_MAX = 0xffffffff;

/**
 * Normalise `maxFrames` for the WASM `usize` parameter. wasm-bindgen coerces numbers with
 * ToInt32 semantics, so `Infinity` would become 0 and negatives would wrap around.
 */
function normalizeMaxFrames(maxFrames: number): number {
  if (Number.isNaN(maxFrames) || maxFrames < 0) {
    throw new RangeError(`maxFrames must be a non-negative number, got ${maxFrames}`);
  }
  return maxFrames >= USIZE_MAX ? USIZE_MAX : Math.trunc(maxFrames);
}

function offsetOptions(options: OffsetOptions) {
  return {
    hopLength: options.hopLength ?? 128,
    winLength: options.winLength ?? 256,
    nfft: options.nfft ?? 512,
    maxFrames: normalizeMaxFrames(options.maxFrames ?? 2000),
  };
}

/**
 * Find the offset between two mono PCM buffers sampled at `sampleRate`.
 * Equivalent of Python `find_offset_between_buffers`. Initialises the WASM core if needed.
 */
export async function findOffsetBetweenBuffers(
  buffer1: ArrayLike<number>,
  buffer2: ArrayLike<number>,
  sampleRate: number,
  options: OffsetOptions = {},
): Promise<OffsetResult> {
  await initWasm();
  return findOffsetBetweenBuffersSync(buffer1, buffer2, sampleRate, options);
}

/** Synchronous variant of `findOffsetBetweenBuffers`. Requires `await initWasm()` beforehand. */
export function findOffsetBetweenBuffersSync(
  buffer1: ArrayLike<number>,
  buffer2: ArrayLike<number>,
  sampleRate: number,
  options: OffsetOptions = {},
): OffsetResult {
  const core = wasm();
  try {
    const opts = offsetOptions(options);
    const result = core.findOffsetBetweenBuffers(
      toFloat32(buffer1), toFloat32(buffer2), sampleRate,
      opts.nfft, opts.winLength, opts.hopLength, opts.maxFrames,
    ) as WasmOffsetResult;
    return readOffsetResult(result);
  } catch (error) {
    translateWasmError(error);
  }
}

/** Internal path used by file decoding so channel downmix and offset analysis stay in WASM. */
export async function findOffsetBetweenPlanarAudio(
  audio1: PlanarAudio,
  audio2: PlanarAudio,
  sampleRate: number,
  options: OffsetOptions = {},
): Promise<OffsetResult> {
  await initWasm();
  const core = wasm();
  const opts = offsetOptions(options);
  try {
    const result = core.findOffsetBetweenChannels(
      audio1.samples, audio1.channels, audio1.length,
      audio2.samples, audio2.channels, audio2.length,
      sampleRate, opts.nfft, opts.winLength, opts.hopLength, opts.maxFrames,
    ) as WasmOffsetResult;
    return readOffsetResult(result);
  } catch (error) {
    translateWasmError(error);
  }
}
