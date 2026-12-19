//! Direct f64 escape-time iteration with a smooth (continuous) iteration count.
//!
//! This is the shallow-zoom path: plain `z ← z² + c` in `f64`, no perturbation. It is also
//! the ground truth that later fast paths (perturbation, BLA, GPU) are tested against.
//! See `documentation/architecture.md` §3.6.

/// Escape radius `R`. A large radius makes the smooth iteration count accurate: the error of
/// the `μ` approximation shrinks like `|c| / R²`.
pub const ESCAPE_RADIUS: f64 = 256.0;

/// `R²`, compared against `|z|²` so that the loop needs no square root.
pub const ESCAPE_RADIUS_SQ: f64 = ESCAPE_RADIUS * ESCAPE_RADIUS;

/// Outcome of iterating one point `c`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Escape {
    /// The orbit left the escape radius.
    Escaped {
        /// Index `n` of the first iterate with `|z_n| > R`, counting `z_1 = c` as 1.
        iter: u32,
        /// Smooth iteration count `μ = n + 1 − log₂(ln|z_n|)`. Continuous in `c`, including
        /// across the boundaries where `iter` jumps.
        mu: f64,
    },
    /// The orbit stayed within the escape radius for all `max_iter` iterations.
    Interior,
}

/// Iterates `z ← z² + c` from `z = 0` for at most `max_iter` steps and reports whether and how
/// fast the orbit escaped.
///
/// A `NaN` coordinate never satisfies the bail-out test and so reports [`Escape::Interior`].
#[must_use]
pub fn escape_time(c_re: f64, c_im: f64, max_iter: u32) -> Escape {
    let (mut x, mut y) = (0.0_f64, 0.0_f64);
    // x², y² are reused by the next step's real part and by the bail-out test.
    let (mut x2, mut y2) = (0.0_f64, 0.0_f64);
    for n in 1..=max_iter {
        // The imaginary part must use the old x, so it is computed first.
        y = 2.0 * x * y + c_im;
        x = x2 - y2 + c_re;
        x2 = x * x;
        y2 = y * y;
        let abs_z_sq = x2 + y2;
        if abs_z_sq > ESCAPE_RADIUS_SQ {
            return Escape::Escaped {
                iter: n,
                mu: smooth_mu(n, abs_z_sq),
            };
        }
    }
    Escape::Interior
}

/// Smooth iteration count `μ = n + 1 − log₂(ln|z_n|)` from the escape index `n` and the
/// squared magnitude `|z_n|²` of the first iterate outside the escape radius.
///
/// Shared by every iteration path so that they all produce the same `μ` for the same orbit.
#[must_use]
pub fn smooth_mu(n: u32, abs_z_sq: f64) -> f64 {
    let ln_abs_z = 0.5 * abs_z_sq.ln();
    f64::from(n) + 1.0 - ln_abs_z.log2()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX_ITER: u32 = 10_000;

    fn mu_of(c_re: f64, c_im: f64) -> (u32, f64) {
        match escape_time(c_re, c_im, MAX_ITER) {
            Escape::Escaped { iter, mu } => (iter, mu),
            Escape::Interior => panic!("({c_re}, {c_im}) should escape"),
        }
    }

    #[test]
    fn known_interior_points() {
        // 0.5i lies inside the main cardioid, which crosses the imaginary axis at about ±0.65i.
        for (re, im) in [(0.0, 0.0), (-1.0, 0.0), (-0.1, 0.1), (0.0, 0.5)] {
            assert_eq!(
                escape_time(re, im, MAX_ITER),
                Escape::Interior,
                "({re}, {im})"
            );
        }
    }

    #[test]
    fn known_escaping_points_have_finite_positive_mu() {
        for (re, im) in [(1.0, 0.0), (0.0, 1.1), (-2.1, 0.0)] {
            let (_, mu) = mu_of(re, im);
            assert!(mu.is_finite() && mu > 0.0, "({re}, {im}): mu = {mu}");
        }
    }

    #[test]
    fn escape_index_matches_hand_computed_orbit() {
        // c = 1: z = 1, 2, 5, 26, 677 → |z_5| > 256.
        let (iter, mu) = mu_of(1.0, 0.0);
        assert_eq!(iter, 5);
        let expected = 6.0 - (677.0_f64).ln().log2();
        assert!(
            (mu - expected).abs() < 1e-12,
            "mu = {mu}, expected {expected}"
        );
    }

    #[test]
    fn max_iter_limits_the_iteration() {
        // c = 1 needs 5 iterations to escape.
        assert_eq!(escape_time(1.0, 0.0, 4), Escape::Interior);
        assert!(matches!(
            escape_time(1.0, 0.0, 5),
            Escape::Escaped { iter: 5, .. }
        ));
        assert_eq!(escape_time(1.0, 0.0, 0), Escape::Interior);
    }

    #[test]
    fn nan_is_reported_as_interior() {
        assert_eq!(escape_time(f64::NAN, 0.0, MAX_ITER), Escape::Interior);
    }

    #[test]
    fn mu_stays_within_its_band_around_iter() {
        // R < |z_n| ≤ R² + |c|, so μ lies in [n + 1 − log₂ ln(R² + |c|), n + 1 − log₂ ln R).
        // Every c sampled below has |c| < 3.
        let hi = 1.0 - ESCAPE_RADIUS.ln().log2();
        let lo = 1.0 - (ESCAPE_RADIUS_SQ + 3.0).ln().log2();
        for k in 0..400 {
            let t = f64::from(k) / 400.0 * std::f64::consts::TAU;
            let (re, im) = (-0.75 + 1.6 * t.cos(), 1.6 * t.sin());
            if let Escape::Escaped { iter, mu } = escape_time(re, im, MAX_ITER) {
                let rel = mu - f64::from(iter);
                assert!(rel >= lo && rel < hi, "({re}, {im}): mu - iter = {rel}");
            }
        }
    }

    #[test]
    fn mu_is_continuous_across_iteration_boundaries() {
        // Walk along the real axis from 2.5 down towards the cusp at 0.25; `iter` jumps many
        // times while μ must change only slightly between neighbouring samples.
        let steps = 20_000;
        let (start, end) = (2.5, 0.3);
        let mut prev = mu_of(start, 0.0);
        let mut boundaries = 0;
        for k in 1..=steps {
            let re = start + (end - start) * f64::from(k) / f64::from(steps);
            let cur = mu_of(re, 0.0);
            if cur.0 != prev.0 {
                boundaries += 1;
            }
            assert!(
                (cur.1 - prev.1).abs() < 0.05,
                "jump at re = {re}: {prev:?} -> {cur:?}"
            );
            prev = cur;
        }
        assert!(
            boundaries >= 5,
            "only {boundaries} iteration boundaries crossed"
        );
    }
}
