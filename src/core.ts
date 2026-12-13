/**
 * Low-level building blocks backed by the Rust/WASM core, operating on plain JS matrices.
 * All functions are synchronous and require `await initWasm()` first.
 * (findOffsetBetweenBuffers keeps intermediate matrices inside WASM and doesn't use these.)
 */
import { wasm } from './wasm.js';

/** Row-major matrix of shape [rows, cols]. */
export interface Matrix {
  data: Float64Array;
  rows: number;
  cols: number;
}

export interface MfccOptions {
  sampleRate: number;
  nfft?: number;
  winLength?: number;
  hopLength?: number;
  nMfcc?: number;
  nMels?: number;
  fmin?: number;
  fmax?: number;
  topDb?: number;
  amin?: number;
}

/** librosa-compatible MFCC: same as `np.transpose(librosa.feature.mfcc(...))`. Defaults follow librosa. */
export function mfcc(samples: ArrayLike<number>, options: MfccOptions): Matrix {
  const sr = options.sampleRate;
  const nfft = options.nfft ?? 2048;
  const winLength = options.winLength ?? nfft;
  const hopLength = options.hopLength ?? winLength >> 2;
  const input = samples instanceof Float32Array ? samples : Float32Array.from(samples);
  const m = wasm().mfcc(
    input, sr, nfft, winLength, hopLength,
    options.nMfcc ?? 20, options.nMels ?? 128,
    options.fmin ?? 0, options.fmax ?? sr / 2,
    options.topDb ?? 80, options.amin ?? 1e-10,
  );
  try {
    return { data: m.data(), rows: m.rows, cols: m.cols };
  } finally {
    m.free();
  }
}

/** Standardise each column to zero mean / unit population variance, in place (Python `std_mfcc`). */
export function standardizeColumns(m: Matrix): Matrix {
  const w = new (wasm().Matrix)(m.data, m.rows, m.cols);
  try {
    w.standardize();
    m.data.set(w.data());
    return m;
  } finally {
    w.free();
  }
}

/** Python `cross_correlation`: returns the curve and the searched offset range. */
export function crossCorrelation(
  mfcc1: Matrix,
  mfcc2: Matrix,
  nframes: number,
): { c: Float64Array; oMin: number; oMax: number } {
  const core = wasm();
  const a = new core.Matrix(mfcc1.data, mfcc1.rows, mfcc1.cols);
  try {
    const b = new core.Matrix(mfcc2.data, mfcc2.rows, mfcc2.cols);
    try {
      const xc = core.crossCorrelation(a, b, nframes);
      try {
        return { c: xc.c(), oMin: xc.oMin, oMax: xc.oMax };
      } finally {
        xc.free();
      }
    } finally {
      b.free();
    }
  } finally {
    a.free();
  }
}
