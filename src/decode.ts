/**
 * Browser audio decoding. Replaces the Python version's ffmpeg step
 * (`-ac 1 -ar fs -t trim -acodec pcm_s16le`) with the Web Audio API:
 * decode any browser-supported format and resample to `sampleRate`. Rust/WASM
 * performs channel downmixing and PCM quantisation.
 */
import { initWasm, wasm } from './wasm.js';

/** Anything we can get audio bytes from. Strings/URLs are fetched. */
export type AudioSource = Blob | ArrayBuffer | ArrayBufferView | AudioBuffer | string | URL;

export interface DecodeOptions {
  /** Target sample rate in Hz. */
  sampleRate: number;
  /** Keep only the first `trim` seconds. */
  trim?: number;
  /** Optional fetch init used when `source` is a URL. */
  fetchInit?: RequestInit;
}

/** Packed planar channels returned by the Web Audio decode stage. */
export interface DecodedAudioChannels {
  samples: Float32Array;
  channels: number;
  length: number;
}

type OfflineCtor = new (channels: number, length: number, sampleRate: number) => OfflineAudioContext;

function offlineContextCtor(): OfflineCtor {
  const g = globalThis as unknown as {
    OfflineAudioContext?: OfflineCtor;
    webkitOfflineAudioContext?: OfflineCtor;
  };
  const Ctor = g.OfflineAudioContext ?? g.webkitOfflineAudioContext;
  if (!Ctor) {
    throw new Error(
      'OfflineAudioContext is not available. Decode audio on the main thread of a browser, ' +
        'or decode it yourself and call findOffsetBetweenBuffers().',
    );
  }
  return Ctor;
}

function isAudioBuffer(x: unknown): x is AudioBuffer {
  return typeof AudioBuffer !== 'undefined' && x instanceof AudioBuffer;
}

async function toArrayBuffer(source: Exclude<AudioSource, AudioBuffer>, init?: RequestInit): Promise<ArrayBuffer> {
  if (typeof source === 'string' || source instanceof URL) {
    const res = await fetch(source, init);
    if (!res.ok) throw new Error(`Failed to fetch audio (${res.status} ${res.statusText})`);
    return res.arrayBuffer();
  }
  if (source instanceof ArrayBuffer) return source.slice(0); // decodeAudioData detaches its input
  if (ArrayBuffer.isView(source)) {
    const copy = new Uint8Array(source.byteLength);
    copy.set(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
    return copy.buffer;
  }
  return (source as Blob).arrayBuffer();
}

function decodeAudioData(ctx: BaseAudioContext, data: ArrayBuffer): Promise<AudioBuffer> {
  // Callback form for older Safari, promise form everywhere else.
  return new Promise((resolve, reject) => {
    const p = ctx.decodeAudioData(data, resolve, (e) => reject(e ?? new Error('Unable to decode audio data')));
    if (p && typeof p.then === 'function') p.then(resolve, reject);
  });
}

async function resample(buffer: AudioBuffer, sampleRate: number): Promise<AudioBuffer> {
  if (buffer.sampleRate === sampleRate) return buffer;
  const Ctor = offlineContextCtor();
  const length = Math.max(1, Math.ceil(buffer.duration * sampleRate));
  const ctx = new Ctor(buffer.numberOfChannels, length, sampleRate);
  const src = ctx.createBufferSource();
  src.buffer = buffer;
  src.connect(ctx.destination);
  src.start();
  return ctx.startRendering();
}

/**
 * Decode `source` to mono PCM at `sampleRate`, scaled like 16-bit integer
 * samples (what the reference implementation reads from its ffmpeg WAV).
 */
export async function decodeAudio(source: AudioSource, options: DecodeOptions): Promise<Float32Array> {
  const decoded = await decodeAudioChannels(source, options);
  await initWasm();
  return wasm().downmixPcm16(decoded.samples, decoded.channels, decoded.length);
}

/** Decode/resample audio and pack its channels without downmixing. Internal to the file API. */
export async function decodeAudioChannels(
  source: AudioSource,
  options: DecodeOptions,
): Promise<DecodedAudioChannels> {
  const { sampleRate, trim } = options;
  let buffer: AudioBuffer;
  if (isAudioBuffer(source)) {
    buffer = await resample(source, sampleRate);
  } else {
    const data = await toArrayBuffer(source, options.fetchInit);
    // decodeAudioData resamples to the context's rate.
    const ctx = new (offlineContextCtor())(1, 1, sampleRate);
    buffer = await resample(await decodeAudioData(ctx, data), sampleRate);
  }

  let length = buffer.length;
  if (trim != null && trim > 0) length = Math.min(length, Math.round(trim * sampleRate));

  const channels = buffer.numberOfChannels;
  const samples = new Float32Array(length * channels);
  for (let c = 0; c < channels; c++) {
    samples.set(buffer.getChannelData(c).subarray(0, length), c * length);
  }
  return { samples, channels, length };
}
