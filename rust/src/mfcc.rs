//! MFCC computation reproducing `librosa.feature.mfcc` with librosa's defaults (librosa >= 0.10):
//!
//! * `stft(center=True, pad_mode="constant", window="hann")` -> `|X|^2`
//! * mel filterbank (Slaney mel scale, Slaney area normalisation)
//! * `power_to_db(ref=1.0, amin, top_db)`
//! * DCT-II, `norm="ortho"`, first `n_mfcc` coefficients

use realfft::RealFftPlanner;

#[derive(Clone, Debug)]
pub struct MfccParams {
    pub sample_rate: f64,
    pub nfft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub n_mfcc: usize,
    pub n_mels: usize,
    pub fmin: f64,
    pub fmax: f64,
    pub top_db: f64,
    pub amin: f64,
}

// --- Slaney mel scale (librosa htk=False) ---------------------------------
const F_SP: f64 = 200.0 / 3.0;
const MIN_LOG_HZ: f64 = 1000.0;
const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;

#[inline]
fn log_step() -> f64 {
    6.4f64.ln() / 27.0
}

pub fn hz_to_mel(f: f64) -> f64 {
    if f >= MIN_LOG_HZ {
        MIN_LOG_MEL + (f / MIN_LOG_HZ).ln() / log_step()
    } else {
        f / F_SP
    }
}

pub fn mel_to_hz(m: f64) -> f64 {
    if m >= MIN_LOG_MEL {
        MIN_LOG_HZ * (log_step() * (m - MIN_LOG_MEL)).exp()
    } else {
        F_SP * m
    }
}

/// Mel filterbank stored densely ([n_mels, n_bins]) with the non-zero range of each filter.
pub struct MelBank {
    pub n_bins: usize,
    pub weights: Vec<f64>,
    pub start: Vec<usize>,
    pub end: Vec<usize>,
}

/// Equivalent of `librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax, htk=False, norm="slaney")`.
pub fn mel_filter_bank(sample_rate: f64, nfft: usize, n_mels: usize, fmin: f64, fmax: f64) -> MelBank {
    let n_bins = nfft / 2 + 1;
    let mel_min = hz_to_mel(fmin);
    let mel_max = hz_to_mel(fmax);
    let mel_f: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * i as f64 / (n_mels + 1) as f64))
        .collect();

    let mut weights = vec![0.0; n_mels * n_bins];
    let mut start = vec![0; n_mels];
    let mut end = vec![0; n_mels];
    for m in 0..n_mels {
        let (lo, ce, hi) = (mel_f[m], mel_f[m + 1], mel_f[m + 2]);
        let enorm = 2.0 / (hi - lo);
        let row = &mut weights[m * n_bins..(m + 1) * n_bins];
        let mut first = None;
        let mut last = 0;
        for (k, w) in row.iter_mut().enumerate() {
            let f = k as f64 * sample_rate / nfft as f64;
            let lower = (f - lo) / (ce - lo);
            let upper = (hi - f) / (hi - ce);
            let v = lower.min(upper).max(0.0) * enorm;
            *w = v;
            if v > 0.0 {
                first.get_or_insert(k);
                last = k + 1;
            }
        }
        start[m] = first.unwrap_or(0);
        end[m] = if first.is_some() { last } else { 0 };
    }
    MelBank { n_bins, weights, start, end }
}

/// Periodic Hann window of `win_length`, zero-padded (centred) to `nfft`.
fn padded_hann(win_length: usize, nfft: usize) -> Vec<f64> {
    let mut w = vec![0.0; nfft];
    let lpad = (nfft - win_length) / 2;
    for n in 0..win_length {
        w[lpad + n] = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / win_length as f64).cos();
    }
    w
}

/// Orthonormal DCT-II basis, [n_out, n_in].
fn dct_matrix(n_out: usize, n_in: usize) -> Vec<f64> {
    let mut d = vec![0.0; n_out * n_in];
    for k in 0..n_out {
        let scale = if k == 0 { (1.0 / n_in as f64).sqrt() } else { (2.0 / n_in as f64).sqrt() };
        for n in 0..n_in {
            d[k * n_in + n] =
                scale * (std::f64::consts::PI * k as f64 * (2 * n + 1) as f64 / (2 * n_in) as f64).cos();
        }
    }
    d
}

/// Number of STFT frames librosa produces with `center=True`.
pub fn frame_count(len: usize, nfft: usize, hop: usize) -> usize {
    let padded = len + 2 * (nfft / 2);
    if padded < nfft {
        0
    } else {
        1 + (padded - nfft) / hop
    }
}

/// Calls `cb(frame, mel_power)` for every frame of the mel power spectrogram.
fn for_each_mel_frame<F: FnMut(usize, &[f64])>(
    y: &[f32],
    nfft: usize,
    hop: usize,
    window: &[f64],
    bank: &MelBank,
    n_frames: usize,
    mut cb: F,
) -> Result<(), String> {
    let r2c = RealFftPlanner::<f64>::new().plan_fft_forward(nfft);
    let mut input = r2c.make_input_vec();
    let mut spectrum = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let mut power = vec![0.0; bank.n_bins];
    let n_mels = bank.start.len();
    let mut mel = vec![0.0; n_mels];
    let pad = (nfft / 2) as isize;
    let len = y.len() as isize;

    for t in 0..n_frames {
        let offset = (t * hop) as isize - pad;
        for (n, slot) in input.iter_mut().enumerate() {
            let i = offset + n as isize;
            *slot = if i >= 0 && i < len { y[i as usize] as f64 * window[n] } else { 0.0 };
        }
        r2c.process_with_scratch(&mut input, &mut spectrum, &mut scratch)
            .map_err(|e| e.to_string())?;
        for (p, s) in power.iter_mut().zip(spectrum.iter()) {
            *p = s.norm_sqr();
        }
        for m in 0..n_mels {
            let row = &bank.weights[m * bank.n_bins..];
            let mut acc = 0.0;
            for k in bank.start[m]..bank.end[m] {
                acc += row[k] * power[k];
            }
            mel[m] = acc;
        }
        cb(t, &mel);
    }
    Ok(())
}

/// Compute MFCCs as a row-major [frames, n_mfcc] matrix (= `np.transpose(librosa.feature.mfcc(...))`).
/// Returns `(data, rows)`.
pub fn mfcc(y: &[f32], p: &MfccParams) -> Result<(Vec<f64>, usize), String> {
    if p.sample_rate.is_nan() || p.sample_rate <= 0.0 {
        return Err("sampleRate must be > 0".into());
    }
    if p.nfft < 2 || p.hop_length == 0 || p.win_length == 0 || p.win_length > p.nfft {
        return Err("require nfft >= 2, hopLength >= 1 and 1 <= winLength <= nfft".into());
    }
    if p.n_mels == 0 || p.n_mfcc == 0 || p.n_mfcc > p.n_mels {
        return Err("require 1 <= nMfcc <= nMels".into());
    }

    let window = padded_hann(p.win_length, p.nfft);
    let bank = mel_filter_bank(p.sample_rate, p.nfft, p.n_mels, p.fmin, p.fmax);
    let dct = dct_matrix(p.n_mfcc, p.n_mels);
    let n_frames = frame_count(y.len(), p.nfft, p.hop_length);
    if n_frames == 0 {
        return Ok((Vec::new(), 0));
    }

    // Pass 1: global maximum of the mel power, needed for the top_db clamp.
    let mut max_power = 0.0f64;
    for_each_mel_frame(y, p.nfft, p.hop_length, &window, &bank, n_frames, |_, mel| {
        for &v in mel {
            max_power = max_power.max(v);
        }
    })?;
    let floor_db = 10.0 * max_power.max(p.amin).log10() - p.top_db;

    // Pass 2: log-mel -> clamp -> DCT.
    let n_mels = p.n_mels;
    let n_mfcc = p.n_mfcc;
    let mut out = vec![0.0; n_frames * n_mfcc];
    let mut log_mel = vec![0.0; n_mels];
    for_each_mel_frame(y, p.nfft, p.hop_length, &window, &bank, n_frames, |t, mel| {
        for (l, &v) in log_mel.iter_mut().zip(mel) {
            *l = (10.0 * v.max(p.amin).log10()).max(floor_db);
        }
        let row = &mut out[t * n_mfcc..(t + 1) * n_mfcc];
        for (k, o) in row.iter_mut().enumerate() {
            let basis = &dct[k * n_mels..(k + 1) * n_mels];
            *o = basis.iter().zip(&log_mel).map(|(a, b)| a * b).sum();
        }
    })?;
    Ok((out, n_frames))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_scale_roundtrip() {
        for f in [0.0, 100.0, 999.0, 1000.0, 2500.0, 4000.0] {
            assert!((mel_to_hz(hz_to_mel(f)) - f).abs() < 1e-9);
        }
    }

    #[test]
    fn frame_count_matches_librosa() {
        // librosa: 1 + len // hop for center=True when nfft is even
        assert_eq!(frame_count(16000, 512, 128), 126);
        assert_eq!(frame_count(0, 512, 128), 1);
    }

    #[test]
    fn mfcc_shape() {
        let y: Vec<f32> = (0..8000).map(|i| (i as f32 * 0.05).sin() * 1000.0).collect();
        let p = MfccParams {
            sample_rate: 8000.0, nfft: 512, win_length: 256, hop_length: 128,
            n_mfcc: 26, n_mels: 128, fmin: 0.0, fmax: 4000.0, top_db: 80.0, amin: 1e-10,
        };
        let (data, rows) = mfcc(&y, &p).unwrap();
        assert_eq!(rows, 63);
        assert_eq!(data.len(), 63 * 26);
        assert!(data.iter().all(|v| v.is_finite()));
    }
}
