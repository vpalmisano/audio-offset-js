//! WebAssembly bindings for the audio-offset-js core: channel downmixing, offset analysis, MFCC
//! extraction and correlation (port of BBC audio-offset-finder, Apache-2.0).
//!
//! Matrices stay inside WASM memory as opaque `Matrix` handles so the (potentially large) MFCC
//! arrays are not copied back and forth between steps. Call `.free()` on handles from JS.

#![allow(clippy::needless_range_loop)] // index loops read better for strided matrix code

use wasm_bindgen::prelude::*;

pub mod mfcc;
pub mod xcorr;

const N_MFCC: usize = 26;
const N_MELS: usize = 128;
const TOP_DB: f64 = 80.0;
const AMIN: f64 = 1e-10;
const TOO_SHORT: &str =
    "Not enough audio to analyse - try longer clips, less trimming, or higher resolution.";

fn downmix_planar(
    channels: &[f32],
    channel_count: usize,
    length: usize,
) -> Result<Vec<f32>, String> {
    if channel_count == 0 {
        return Err("channel_count must be greater than zero".to_string());
    }
    let expected = channel_count
        .checked_mul(length)
        .ok_or_else(|| "channel sample count is too large".to_string())?;
    if channels.len() != expected {
        return Err("channel data length must equal channel_count * length".to_string());
    }

    let mut mono = vec![0.0f32; length];
    for channel in 0..channel_count {
        let offset = channel * length;
        for i in 0..length {
            mono[i] += channels[offset + i];
        }
    }

    let scale = 32768.0 / channel_count as f64;
    for sample in &mut mono {
        // Match JavaScript Math.round (ties toward positive infinity).
        let rounded = ((*sample as f64) * scale + 0.5).floor();
        *sample = if rounded > 32767.0 {
            32767.0
        } else if rounded < -32768.0 {
            -32768.0
        } else {
            rounded as f32
        };
    }
    Ok(mono)
}

fn find_offset(
    samples1: &[f32],
    samples2: &[f32],
    sample_rate: f64,
    nfft: usize,
    win_length: usize,
    hop_length: usize,
    max_frames: usize,
) -> Result<OffsetResult, JsError> {
    let params = mfcc::MfccParams {
        sample_rate,
        nfft,
        win_length,
        hop_length,
        n_mfcc: N_MFCC,
        n_mels: N_MELS,
        fmin: 0.0,
        fmax: sample_rate / 2.0,
        top_db: TOP_DB,
        amin: AMIN,
    };
    let (mut mfcc1, rows1) = mfcc::mfcc(samples1, &params).map_err(|e| JsError::new(&e))?;
    let (mut mfcc2, rows2) = mfcc::mfcc(samples2, &params).map_err(|e| JsError::new(&e))?;
    xcorr::standardize_columns(&mut mfcc1, rows1, N_MFCC);
    xcorr::standardize_columns(&mut mfcc2, rows2, N_MFCC);

    let nframes = (rows1 / 3).min(rows2).min(max_frames);
    if nframes < 10 {
        return Err(JsError::new(TOO_SHORT));
    }

    let (correlation, o_min, o_max) =
        xcorr::cross_correlation(&mfcc1, rows1, &mfcc2, rows2, N_MFCC, nframes)
            .map_err(|e| JsError::new(&e))?;

    let mut max_index = 0;
    let mut sum = 0.0;
    for i in 0..correlation.len() {
        if correlation[i] > correlation[max_index] {
            max_index = i;
        }
        sum += correlation[i];
    }
    let mean = sum / correlation.len() as f64;
    let variance =
        correlation.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / correlation.len() as f64;
    let std = variance.sqrt();

    let mut frame_offset = max_index as i64;
    if frame_offset >= o_max {
        frame_offset -= correlation.len() as i64;
    }
    let time_scale = hop_length as f64 / sample_rate;
    let standard_score = if std < 1e-10 {
        f64::INFINITY
    } else {
        (correlation[max_index] - mean) / std
    };

    Ok(OffsetResult {
        correlation,
        time_offset: frame_offset as f64 * time_scale,
        frame_offset,
        standard_score,
        time_scale,
        earliest_frame_offset: o_min,
        latest_frame_offset: o_max,
    })
}

/// Mono PCM offset result.
#[wasm_bindgen]
pub struct OffsetResult {
    correlation: Vec<f64>,
    time_offset: f64,
    frame_offset: i64,
    standard_score: f64,
    time_scale: f64,
    earliest_frame_offset: i64,
    latest_frame_offset: i64,
}

#[wasm_bindgen]
impl OffsetResult {
    pub fn correlation(&self) -> Vec<f64> {
        self.correlation.clone()
    }

    #[wasm_bindgen(getter, js_name = timeOffset)]
    pub fn time_offset(&self) -> f64 {
        self.time_offset
    }

    #[wasm_bindgen(getter, js_name = frameOffset)]
    pub fn frame_offset(&self) -> f64 {
        self.frame_offset as f64
    }

    #[wasm_bindgen(getter, js_name = standardScore)]
    pub fn standard_score(&self) -> f64 {
        self.standard_score
    }

    #[wasm_bindgen(getter, js_name = timeScale)]
    pub fn time_scale(&self) -> f64 {
        self.time_scale
    }

    #[wasm_bindgen(getter, js_name = earliestFrameOffset)]
    pub fn earliest_frame_offset(&self) -> f64 {
        self.earliest_frame_offset as f64
    }

    #[wasm_bindgen(getter, js_name = latestFrameOffset)]
    pub fn latest_frame_offset(&self) -> f64 {
        self.latest_frame_offset as f64
    }
}

/// Find the offset between two mono PCM buffers.
#[wasm_bindgen(js_name = findOffsetBetweenBuffers)]
#[allow(clippy::too_many_arguments)]
pub fn find_offset_between_buffers(
    samples1: &[f32],
    samples2: &[f32],
    sample_rate: f64,
    nfft: usize,
    win_length: usize,
    hop_length: usize,
    max_frames: usize,
) -> Result<OffsetResult, JsError> {
    find_offset(
        samples1,
        samples2,
        sample_rate,
        nfft,
        win_length,
        hop_length,
        max_frames,
    )
}

/// Downmix and compare two planar multichannel PCM buffers.
#[wasm_bindgen(js_name = findOffsetBetweenChannels)]
#[allow(clippy::too_many_arguments)]
pub fn find_offset_between_channels(
    samples1: &[f32],
    channels1: usize,
    length1: usize,
    samples2: &[f32],
    channels2: usize,
    length2: usize,
    sample_rate: f64,
    nfft: usize,
    win_length: usize,
    hop_length: usize,
    max_frames: usize,
) -> Result<OffsetResult, JsError> {
    let mono1 = downmix_planar(samples1, channels1, length1).map_err(|e| JsError::new(&e))?;
    let mono2 = downmix_planar(samples2, channels2, length2).map_err(|e| JsError::new(&e))?;
    find_offset(
        &mono1,
        &mono2,
        sample_rate,
        nfft,
        win_length,
        hop_length,
        max_frames,
    )
}

/// Downmix planar channel samples and quantise them like signed 16-bit PCM.
#[wasm_bindgen(js_name = downmixPcm16)]
pub fn downmix_pcm16(
    channels: &[f32],
    channel_count: usize,
    length: usize,
) -> Result<Vec<f32>, JsError> {
    downmix_planar(channels, channel_count, length).map_err(|e| JsError::new(&e))
}

/// Row-major [rows, cols] matrix of f64 living in WASM memory.
#[wasm_bindgen]
pub struct Matrix {
    data: Vec<f64>,
    rows: usize,
    cols: usize,
}

#[wasm_bindgen]
impl Matrix {
    /// Build a matrix from row-major data (copied into WASM memory).
    #[wasm_bindgen(constructor)]
    pub fn new(data: Vec<f64>, rows: usize, cols: usize) -> Result<Matrix, JsError> {
        if data.len() != rows * cols {
            return Err(JsError::new("data length must equal rows * cols"));
        }
        Ok(Matrix { data, rows, cols })
    }

    #[wasm_bindgen(getter)]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[wasm_bindgen(getter)]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Copy of the row-major data as a Float64Array.
    pub fn data(&self) -> Vec<f64> {
        self.data.clone()
    }

    /// Standardise each column (zero mean, unit population variance), in place.
    pub fn standardize(&mut self) {
        xcorr::standardize_columns(&mut self.data, self.rows, self.cols);
    }
}

/// librosa-compatible MFCC of mono PCM `samples`. Returns a [frames, nMfcc] matrix.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn mfcc(
    samples: &[f32],
    sample_rate: f64,
    nfft: usize,
    win_length: usize,
    hop_length: usize,
    n_mfcc: usize,
    n_mels: usize,
    fmin: f64,
    fmax: f64,
    top_db: f64,
    amin: f64,
) -> Result<Matrix, JsError> {
    let params = mfcc::MfccParams {
        sample_rate, nfft, win_length, hop_length, n_mfcc, n_mels, fmin, fmax, top_db, amin,
    };
    let (data, rows) = mfcc::mfcc(samples, &params).map_err(|e| JsError::new(&e))?;
    Ok(Matrix { data, rows, cols: n_mfcc })
}

/// Result of `crossCorrelation`.
#[wasm_bindgen]
pub struct CrossCorrelation {
    c: Vec<f64>,
    o_min: i64,
    o_max: i64,
}

#[wasm_bindgen]
impl CrossCorrelation {
    /// Copy of the correlation curve as a Float64Array.
    pub fn c(&self) -> Vec<f64> {
        self.c.clone()
    }

    #[wasm_bindgen(getter, js_name = oMin)]
    pub fn o_min(&self) -> f64 {
        self.o_min as f64
    }

    #[wasm_bindgen(getter, js_name = oMax)]
    pub fn o_max(&self) -> f64 {
        self.o_max as f64
    }
}

/// Cross-correlation of two MFCC matrices over `nframes` frames (Python `cross_correlation`).
#[wasm_bindgen(js_name = crossCorrelation)]
pub fn cross_correlation(m1: &Matrix, m2: &Matrix, nframes: usize) -> Result<CrossCorrelation, JsError> {
    if m1.cols != m2.cols {
        return Err(JsError::new("matrices must have the same number of columns"));
    }
    let (c, o_min, o_max) =
        xcorr::cross_correlation(&m1.data, m1.rows, &m2.data, m2.rows, m1.cols, nframes)
            .map_err(|e| JsError::new(&e))?;
    Ok(CrossCorrelation { c, o_min, o_max })
}
