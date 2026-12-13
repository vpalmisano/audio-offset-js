//! Port of `std_mfcc` and `cross_correlation` from BBC audio-offset-finder.

use realfft::RealFftPlanner;

/// Standardise each column of a row-major [rows, cols] matrix to zero mean and unit
/// (population) variance, in place. Constant columns become 0 (numpy would yield NaN).
pub fn standardize_columns(data: &mut [f64], rows: usize, cols: usize) {
    if rows == 0 {
        return;
    }
    for j in 0..cols {
        let mean = (0..rows).map(|i| data[i * cols + j]).sum::<f64>() / rows as f64;
        let var = (0..rows).map(|i| (data[i * cols + j] - mean).powi(2)).sum::<f64>() / rows as f64;
        let std = var.sqrt();
        let inv = if std > 0.0 { 1.0 / std } else { 0.0 };
        for i in 0..rows {
            let v = &mut data[i * cols + j];
            *v = (*v - mean) * inv;
        }
    }
}

/// `s[k] = sum_j (sum_{t<nframes} x[k+t, j] * y[t, j])^2` for `k = 0 ..= x_rows - nframes`,
/// i.e. the squared row norms of `fftconvolve(x, y[:nframes][::-1], mode="valid", axes=0)`.
fn valid_correlation_squares(
    x: &[f64],
    x_rows: usize,
    y: &[f64],
    cols: usize,
    nframes: usize,
) -> Result<Vec<f64>, String> {
    let n_out = x_rows - nframes + 1;
    let mut out = vec![0.0; n_out];
    // Lags k + t never exceed x_rows - 1, so a circular correlation of size >= x_rows never wraps.
    let size = x_rows.next_power_of_two().max(2);
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(size);
    let c2r = planner.plan_fft_inverse(size);
    let mut xin = r2c.make_input_vec();
    let mut yin = r2c.make_input_vec();
    let mut xs = r2c.make_output_vec();
    let mut ys = r2c.make_output_vec();
    let mut corr = c2r.make_output_vec();
    let mut fwd_scratch = r2c.make_scratch_vec();
    let mut inv_scratch = c2r.make_scratch_vec();
    let norm = 1.0 / size as f64;
    let last = xs.len() - 1;

    for j in 0..cols {
        xin.fill(0.0);
        yin.fill(0.0);
        for i in 0..x_rows {
            xin[i] = x[i * cols + j];
        }
        for i in 0..nframes {
            yin[i] = y[i * cols + j];
        }
        r2c.process_with_scratch(&mut xin, &mut xs, &mut fwd_scratch).map_err(|e| e.to_string())?;
        r2c.process_with_scratch(&mut yin, &mut ys, &mut fwd_scratch).map_err(|e| e.to_string())?;
        for (a, b) in xs.iter_mut().zip(ys.iter()) {
            *a *= b.conj();
        }
        // DC and Nyquist bins of a real signal's cross-spectrum are real; clear rounding noise.
        xs[0].im = 0.0;
        xs[last].im = 0.0;
        c2r.process_with_scratch(&mut xs, &mut corr, &mut inv_scratch).map_err(|e| e.to_string())?;
        for (o, &v) in out.iter_mut().zip(corr.iter()) {
            let v = v * norm;
            *o += v * v;
        }
    }
    Ok(out)
}

/// Cross-correlation curve between two (standardised) MFCC matrices, with the same index layout as
/// the Python implementation: `c[0..o_max]` are offsets of m2 within m1 (>= 0), `c[o_max..]` are the
/// negative offsets. Returns `(c, o_min, o_max)`.
pub fn cross_correlation(
    m1: &[f64],
    n1: usize,
    m2: &[f64],
    n2: usize,
    cols: usize,
    nframes: usize,
) -> Result<(Vec<f64>, i64, i64), String> {
    if nframes == 0 || nframes > n1 || nframes > n2 {
        return Err(format!("nframes must be in 1..=min(rows1, rows2), got {nframes} ({n1}, {n2})"));
    }
    let o_min = nframes as i64 - n2 as i64;
    let o_max = n1 as i64 - nframes as i64 + 1;
    let pos = valid_correlation_squares(m1, n1, m2, cols, nframes)?; // length o_max
    let neg = valid_correlation_squares(m2, n2, m1, cols, nframes)?; // length n2 - nframes + 1
    let tail = n2 - nframes;
    let mut c = Vec::with_capacity(pos.len() + tail);
    c.extend(pos.iter().map(|v| v.sqrt()));
    // c[o_max:] = norm(ccs_neg[:0:-1])
    c.extend((0..tail).map(|i| neg[tail - i].sqrt()));
    Ok((c, o_min, o_max))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn naive_valid(x: &[f64], x_rows: usize, y: &[f64], cols: usize, nframes: usize) -> Vec<f64> {
        (0..=x_rows - nframes)
            .map(|k| {
                (0..cols)
                    .map(|j| (0..nframes).map(|t| x[(k + t) * cols + j] * y[t * cols + j]).sum::<f64>().powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect()
    }

    #[test]
    fn fft_correlation_matches_direct() {
        let mut s = 42;
        let (n1, n2, cols, nf) = (97, 61, 5, 20);
        let m1: Vec<f64> = (0..n1 * cols).map(|_| lcg(&mut s)).collect();
        let m2: Vec<f64> = (0..n2 * cols).map(|_| lcg(&mut s)).collect();
        let (c, o_min, o_max) = cross_correlation(&m1, n1, &m2, n2, cols, nf).unwrap();
        assert_eq!(o_min, nf as i64 - n2 as i64);
        assert_eq!(o_max, (n1 - nf + 1) as i64);
        assert_eq!(c.len() as i64, o_max - o_min);

        let pos = naive_valid(&m1, n1, &m2, cols, nf);
        let neg = naive_valid(&m2, n2, &m1, cols, nf);
        let mut expected = pos.clone();
        expected.extend(neg[1..].iter().rev());
        for (a, b) in c.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }

    #[test]
    fn standardize_gives_zero_mean_unit_std() {
        let mut s = 7;
        let (rows, cols) = (50, 3);
        let mut d: Vec<f64> = (0..rows * cols).map(|_| lcg(&mut s) * 10.0 + 3.0).collect();
        standardize_columns(&mut d, rows, cols);
        for j in 0..cols {
            let mean = (0..rows).map(|i| d[i * cols + j]).sum::<f64>() / rows as f64;
            let var = (0..rows).map(|i| (d[i * cols + j] - mean).powi(2)).sum::<f64>() / rows as f64;
            assert!(mean.abs() < 1e-12);
            assert!((var - 1.0).abs() < 1e-12);
        }
    }
}
