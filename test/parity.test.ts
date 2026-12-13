import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { beforeAll, describe, expect, it } from 'vitest';
import {
  crossCorrelation,
  findOffsetBetweenBuffers,
  findOffsetBetweenBuffersSync,
  InsufficientAudioError,
  initWasm,
  mfcc,
  standardizeColumns,
} from '../src/index.js';

beforeAll(() => initWasm());

const dir = fileURLToPath(new URL('./fixtures/', import.meta.url));
const expected = JSON.parse(readFileSync(dir + 'expected.json', 'utf8'));
const FS: number = expected.fs;

function loadI16(name: string): Float64Array {
  const buf = readFileSync(dir + name + '.i16');
  const i16 = new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
  return Float64Array.from(i16);
}

const signals: Record<string, Float64Array> = { a: loadI16('a'), b: loadI16('b'), c: loadI16('c') };

describe('MFCC parity with librosa', () => {
  it('matches librosa.feature.mfcc on 2 s of audio', () => {
    const ref = expected.mfcc_a_2s;
    const m = mfcc(signals.a.subarray(0, 2 * FS), {
      sampleRate: FS, nfft: 512, winLength: 256, hopLength: 128, nMfcc: 26,
    });
    expect(m.rows).toBe(ref.rows);
    expect(m.cols).toBe(ref.cols);
    let maxErr = 0;
    let maxRef = 0;
    for (let i = 0; i < m.data.length; i++) {
      maxErr = Math.max(maxErr, Math.abs(m.data[i] - ref.data[i]));
      maxRef = Math.max(maxRef, Math.abs(ref.data[i]));
    }
    // librosa's mel basis is float32, so allow a small relative error.
    expect(maxErr / maxRef).toBeLessThan(1e-4);
  });
});

describe('offset parity with audio-offset-finder', () => {
  for (const [pair, ref] of Object.entries<any>(expected.pairs)) {
    it(`pair ${pair}`, async () => {
      const [x, y] = pair.split('_');
      const r = await findOffsetBetweenBuffers(signals[x], signals[y], FS);
      expect(r.frameOffset).toBe(ref.frame_offset);
      expect(r.timeOffset).toBeCloseTo(ref.time_offset, 9);
      expect(r.earliestFrameOffset).toBe(ref.earliest_frame_offset);
      expect(r.latestFrameOffset).toBe(ref.latest_frame_offset);
      expect(r.standardScore).toBeCloseTo(ref.standard_score, 2);
      expect(r.correlation.length).toBe(ref.correlation.length);
      let maxRel = 0;
      const peak = Math.max(...ref.correlation);
      for (let i = 0; i < r.correlation.length; i++) {
        maxRel = Math.max(maxRel, Math.abs(r.correlation[i] - ref.correlation[i]) / peak);
      }
      expect(maxRel).toBeLessThan(1e-3);
    });
  }
});

describe('edge cases', () => {
  it('rejects with InsufficientAudioError for very short audio', async () => {
    const short = signals.a.subarray(0, 2000);
    await expect(findOffsetBetweenBuffers(short, short, FS)).rejects.toThrow(InsufficientAudioError);
  });

  it('finds zero offset for identical tracks', async () => {
    const r = await findOffsetBetweenBuffers(signals.a, signals.a, FS);
    expect(r.frameOffset).toBe(0);
  });

  it('sync variant gives the same result', async () => {
    const r1 = await findOffsetBetweenBuffers(signals.a, signals.c, FS);
    const r2 = findOffsetBetweenBuffersSync(signals.a, signals.c, FS);
    expect(r2.frameOffset).toBe(r1.frameOffset);
    expect(r2.standardScore).toBe(r1.standardScore);
  });

  it('low-level wrappers compose to the same correlation', async () => {
    const opts = { sampleRate: FS, nfft: 512, winLength: 256, hopLength: 128, nMfcc: 26 };
    const m1 = standardizeColumns(mfcc(signals.a, opts));
    const m2 = standardizeColumns(mfcc(signals.c, opts));
    const nframes = Math.min(Math.trunc(m1.rows / 3), m2.rows, 2000);
    const { c } = crossCorrelation(m1, m2, nframes);
    const r = await findOffsetBetweenBuffers(signals.a, signals.c, FS);
    expect(Array.from(c)).toEqual(Array.from(r.correlation));
  });

  it('treats maxFrames: Infinity as no cap', async () => {
    const uncapped = await findOffsetBetweenBuffers(signals.a, signals.c, FS, { maxFrames: Infinity });
    const huge = await findOffsetBetweenBuffers(signals.a, signals.c, FS, { maxFrames: 1e7 });
    expect(uncapped.frameOffset).toBe(huge.frameOffset);
    expect(uncapped.correlation.length).toBe(huge.correlation.length);
    expect(findOffsetBetweenBuffersSync(signals.a, signals.c, FS, { maxFrames: Infinity }).frameOffset)
      .toBe(huge.frameOffset);
  });

  it('truncates fractional maxFrames', async () => {
    const r1 = await findOffsetBetweenBuffers(signals.a, signals.c, FS, { maxFrames: 100.9 });
    const r2 = await findOffsetBetweenBuffers(signals.a, signals.c, FS, { maxFrames: 100 });
    expect(r1.correlation.length).toBe(r2.correlation.length);
  });

  it('rejects negative or NaN maxFrames', async () => {
    await expect(findOffsetBetweenBuffers(signals.a, signals.c, FS, { maxFrames: -1 })).rejects.toThrow(RangeError);
    await expect(findOffsetBetweenBuffers(signals.a, signals.c, FS, { maxFrames: NaN })).rejects.toThrow(RangeError);
    expect(() => findOffsetBetweenBuffersSync(signals.a, signals.c, FS, { maxFrames: -1 })).toThrow(RangeError);
  });

  it('surfaces Rust validation errors', () => {
    expect(() => mfcc(signals.a, { sampleRate: FS, nfft: 256, winLength: 512 })).toThrow(/winLength/);
  });
});
