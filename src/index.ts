import { decodeAudioChannels, type AudioSource } from './decode.js';
import {
  findOffsetBetweenPlanarAudio,
  type OffsetOptions,
  type OffsetResult,
} from './offset.js';

export { decodeAudio, type AudioSource, type DecodeOptions } from './decode.js';
export {
  findOffsetBetweenBuffers,
  findOffsetBetweenBuffersSync,
  InsufficientAudioError,
  type OffsetOptions,
  type OffsetResult,
} from './offset.js';
export { mfcc, standardizeColumns, crossCorrelation, type Matrix, type MfccOptions } from './core.js';
export { initWasm, isWasmReady, type WasmSource } from './wasm.js';

export interface FindOffsetOptions extends OffsetOptions {
  /** Sample rate both tracks are resampled to before analysis. Default 8000. */
  sampleRate?: number;
  /** Only analyse the first `trim` seconds of each track. */
  trim?: number;
  /** Passed to fetch() when a source is a URL. */
  fetchInit?: RequestInit;
}

/**
 * Find the time offset between two audio tracks (browser only: uses Web Audio to decode).
 * Equivalent of Python `find_offset_between_files`.
 *
 * @param reference  The reference track.
 * @param comparison The track whose offset relative to `reference` is measured.
 * @returns `timeOffset` > 0 means `comparison` starts after `reference`.
 */
export async function findOffsetBetweenFiles(
  reference: AudioSource,
  comparison: AudioSource,
  options: FindOffsetOptions = {},
): Promise<OffsetResult> {
  const { sampleRate = 8000, trim, fetchInit, ...offsetOptions } = options;
  const [a, b] = await Promise.all([
    decodeAudioChannels(reference, { sampleRate, trim, fetchInit }),
    decodeAudioChannels(comparison, { sampleRate, trim, fetchInit }),
  ]);
  return findOffsetBetweenPlanarAudio(a, b, sampleRate, offsetOptions);
}
