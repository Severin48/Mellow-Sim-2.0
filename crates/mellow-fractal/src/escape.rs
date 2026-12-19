//! Direct f64 escape-time iteration with a smooth (continuous) iteration count.
//!
//! This is the shallow-zoom path: plain `z ← z² + c` in `f64`, no perturbation.
//! [`escape_time`] is the simple reference loop that later fast paths (perturbation, BLA, GPU)
//! are tested against; [`escape_time_fast`] adds interior checks (main cardioid, period-2 bulb,
//! Brent cycle detection) and is what renderers use. See `documentation/architecture.md` §3.6.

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
    /// The orbit stayed within the escape radius for all `max_iter` iterations. The point may
    /// still escape later: a higher `max_iter` can change the answer.
    Interior,
    /// The point is proven interior: it lies in the main cardioid or the period-2 bulb, or its
    /// orbit was caught in an attracting cycle. Only [`escape_time_fast`] reports this, and a
    /// higher `max_iter` would not change it.
    Periodic {
        /// Iterations spent before the proof (0 for the cardioid and bulb tests).
        iter: u32,
    },
}

impl Escape {
    /// `true` unless the orbit escaped (both [`Escape::Interior`] and [`Escape::Periodic`]).
    #[must_use]
    pub fn is_interior(&self) -> bool {
        !matches!(self, Self::Escaped { .. })
    }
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

/// `true` if `c` lies in the main cardioid or the period-2 bulb, the two largest components of
/// the interior. Together they cover most of the interior area of the home view, and a point in
/// either never escapes, so renderers skip the iteration for it.
#[must_use]
pub fn in_cardioid_or_bulb(c_re: f64, c_im: f64) -> bool {
    // Period-2 bulb: the disk of radius 1/4 around -1.
    let xp = c_re + 1.0;
    if xp * xp + c_im * c_im <= 0.0625 {
        return true;
    }
    // Main cardioid: q·(q + x − ¼) ≤ ¼·y² with q = (x − ¼)² + y².
    let xm = c_re - 0.25;
    let y2 = c_im * c_im;
    let q = xm * xm + y2;
    q * (q + xm) <= 0.25 * y2
}

/// First Brent cycle-check interval, in iterations. It doubles each time it runs out.
const FIRST_CYCLE_CHECK_LEN: u32 = 8;

/// [`escape_time`] with interior checks: a point in the main cardioid or the period-2 bulb
/// returns at once, and Brent cycle detection stops orbits that have settled on an attracting
/// cycle. Both report [`Escape::Periodic`].
///
/// `cycle_eps` is the distance (max-norm, per component) below which two iterates count as
/// equal. Pass a value well below the pixel spacing: a large value can misjudge slowly escaping
/// points near parabolic boundary points as interior. With `cycle_eps = 0` only exact repeats
/// count, which floating-point orbits of attracting cycles still reach.
///
/// Escaping points give bit-identical results to [`escape_time`]: the iteration arithmetic is
/// the same.
#[must_use]
pub fn escape_time_fast(c_re: f64, c_im: f64, max_iter: u32, cycle_eps: f64) -> Escape {
    if in_cardioid_or_bulb(c_re, c_im) {
        return Escape::Periodic { iter: 0 };
    }
    let (mut x, mut y) = (0.0_f64, 0.0_f64);
    let (mut x2, mut y2) = (0.0_f64, 0.0_f64);
    // Brent: compare every iterate with a saved one; move the saved point forward after
    // `check_len` steps and double `check_len`, so any cycle length is eventually caught.
    let (mut saved_x, mut saved_y) = (0.0_f64, 0.0_f64);
    let mut check_len = FIRST_CYCLE_CHECK_LEN;
    let mut next_save = FIRST_CYCLE_CHECK_LEN;
    for n in 1..=max_iter {
        // Same arithmetic, in the same order, as `escape_time`.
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
        // `&` instead of `&&`: one branch instead of two in the hot loop.
        if ((x - saved_x).abs() <= cycle_eps) & ((y - saved_y).abs() <= cycle_eps) {
            return Escape::Periodic { iter: n };
        }
        if n == next_save {
            check_len = check_len.saturating_mul(2);
            next_save = next_save.saturating_add(check_len);
            saved_x = x;
            saved_y = y;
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
            other => panic!("({c_re}, {c_im}) should escape, got {other:?}"),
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

    /// Points on a grid around the set, including many just outside the cardioid and bulbs.
    fn grid(n: u32) -> impl Iterator<Item = (f64, f64)> {
        (0..n).flat_map(move |j| {
            (0..n).map(move |i| {
                let re = -2.2 + 2.8 * f64::from(i) / f64::from(n - 1);
                let im = -1.3 + 2.6 * f64::from(j) / f64::from(n - 1);
                (re, im)
            })
        })
    }

    #[test]
    fn cardioid_and_bulb_contain_known_points() {
        for (re, im) in [(0.0, 0.0), (0.2, 0.0), (-0.5, 0.5), (0.0, 0.6), (-1.0, 0.0)] {
            assert!(in_cardioid_or_bulb(re, im), "({re}, {im})");
        }
        // Outside both, though some are interior (other bulbs) and some escape.
        for (re, im) in [
            (0.26, 0.0),
            (-0.75, 0.1),
            (-1.26, 0.0),
            (0.0, 1.0),
            (-0.1, 0.66),
        ] {
            assert!(!in_cardioid_or_bulb(re, im), "({re}, {im})");
        }
    }

    #[test]
    fn cardioid_and_bulb_points_never_escape() {
        for (re, im) in grid(301).filter(|&(re, im)| in_cardioid_or_bulb(re, im)) {
            assert_eq!(
                escape_time(re, im, MAX_ITER),
                Escape::Interior,
                "({re}, {im})"
            );
        }
    }

    #[test]
    fn fast_matches_plain_on_escaping_points_bit_for_bit() {
        for (re, im) in grid(301) {
            let plain = escape_time(re, im, 2000);
            let fast = escape_time_fast(re, im, 2000, 1e-9);
            match plain {
                Escape::Escaped { .. } => assert_eq!(fast, plain, "({re}, {im})"),
                _ => assert!(fast.is_interior(), "({re}, {im}): {fast:?}"),
            }
        }
    }

    #[test]
    fn slow_escapes_near_parabolic_points_are_not_cut_short() {
        // Just outside the cusp (0.25) and the cardioid/bulb joint (-0.75) orbits crawl past a
        // near-fixed point for thousands of steps; the cycle check must not stop them.
        for (re, im) in [
            (0.250_001, 0.0),
            (0.250_000_01, 0.0),
            (-0.75, 1e-5),
            (-0.75, 1e-6),
        ] {
            let plain = escape_time(re, im, 10_000_000);
            assert!(matches!(plain, Escape::Escaped { .. }), "({re}, {im})");
            for eps in [0.0, 1e-12, 1e-10] {
                assert_eq!(
                    escape_time_fast(re, im, 10_000_000, eps),
                    plain,
                    "({re}, {im}) eps {eps}"
                );
            }
        }
    }

    #[test]
    fn cycle_detection_ends_interior_orbits_early() {
        // Period-3 bulb center region and the period-4 bulb near -1.31: outside the cardioid
        // and the period-2 bulb, so only the cycle check can prove them interior.
        for (re, im) in [
            (-0.122, 0.745),
            (-1.31, 0.0),
            (-0.1565, 1.0322),
            (-1.7549, 0.0),
        ] {
            assert!(!in_cardioid_or_bulb(re, im));
            match escape_time_fast(re, im, 1_000_000, 1e-12) {
                Escape::Periodic { iter } => assert!(iter < 10_000, "({re}, {im}): {iter}"),
                other => panic!("({re}, {im}): {other:?}"),
            }
        }
        assert_eq!(
            escape_time_fast(0.0, 0.0, 10, 1e-12),
            Escape::Periodic { iter: 0 }
        );
    }

    #[test]
    fn fast_respects_max_iter_and_nan() {
        assert_eq!(escape_time_fast(1.0, 0.0, 4, 1e-12), Escape::Interior);
        assert_eq!(escape_time_fast(1.0, 0.0, 0, 1e-12), Escape::Interior);
        assert!(escape_time_fast(f64::NAN, 0.0, 100, 1e-12).is_interior());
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
