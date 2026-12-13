"""Generate parity fixtures using the reference BBC audio-offset-finder.

Run with:  npm run fixtures
(= uv run --python 3.12 --with audio-offset-finder scripts/make_fixtures.py)
"""

import json
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import lfilter

from audio_offset_finder.audio_offset_finder import find_offset_between_buffers, mfcc

FS = 8000
OUT = Path(__file__).resolve().parent.parent / "test" / "fixtures"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1234)


def make_signal(seconds: float) -> np.ndarray:
    n = int(seconds * FS)
    t = np.arange(n) / FS
    # Coloured noise gated by random "syllables", plus random tone bursts.
    noise = lfilter([1.0], [1.0, -0.95], rng.standard_normal(n))
    gate = np.repeat(rng.random(int(np.ceil(n / 400))) > 0.5, 400)[:n].astype(float)
    gate = np.convolve(gate, np.hanning(200) / np.hanning(200).sum(), mode="same")
    sig = noise * gate * 0.05
    for _ in range(int(seconds * 3)):
        start = rng.integers(0, n - FS // 4)
        dur = rng.integers(FS // 20, FS // 4)
        f = rng.uniform(150, 3000)
        seg = slice(start, start + dur)
        sig[seg] += 0.3 * np.sin(2 * np.pi * f * t[seg]) * np.hanning(dur)
    sig /= np.max(np.abs(sig)) * 1.1
    return sig


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)


def save(name: str, x: np.ndarray) -> np.ndarray:
    q = to_int16(x)
    q.astype("<i2").tofile(OUT / f"{name}.i16")
    return q.astype(float)


base = make_signal(20.0)
a = save("a", base[: 15 * FS])
# b: delayed by 1.5 s with a different noise floor
delay = int(1.5 * FS)
b_sig = np.concatenate([rng.standard_normal(delay) * 0.002, base[: 15 * FS - delay]])
b_sig = b_sig + rng.standard_normal(len(b_sig)) * 0.003
b = save("b", b_sig)
# c: starts 0.8 s later in the source (negative offset)
adv = int(0.8 * FS)
c = save("c", base[adv : adv + 10 * FS] * 0.6)

expected = {"fs": FS, "librosa": librosa.__version__, "pairs": {}}
for name, (x, y) in {"a_b": (a, b), "a_c": (a, c), "b_a": (b, a)}.items():
    r = find_offset_between_buffers(x, y, FS)
    expected["pairs"][name] = {
        "time_offset": float(r["time_offset"]),
        "frame_offset": r["frame_offset"],
        "standard_score": float(r["standard_score"]),
        "earliest_frame_offset": r["earliest_frame_offset"],
        "latest_frame_offset": r["latest_frame_offset"],
        "correlation": [float(v) for v in r["correlation"]],
    }

# Raw (unstandardised) MFCCs of the first 2 s of `a`, to check the feature extraction itself.
m = mfcc(a[: 2 * FS], win_length=256, nfft=512, fs=FS, hop_length=128, numcep=26)[0]
expected["mfcc_a_2s"] = {"rows": m.shape[0], "cols": m.shape[1], "data": [float(v) for v in m.ravel()]}

(OUT / "expected.json").write_text(json.dumps(expected))
print("librosa", librosa.__version__)
for k, v in expected["pairs"].items():
    print(k, v["time_offset"], v["frame_offset"], round(v["standard_score"], 3), len(v["correlation"]))
