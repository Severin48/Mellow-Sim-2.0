//! Ground truth: direct iteration of sample pixels in arbitrary precision, slow but exact, and
//! the criteria a fast tier (perturbation, BLA) must meet to "match" it.
//!
//! See `documentation/architecture.md` §8.

use mellow_math::{BigComplex, BigFloat, FloatExp};

use crate::escape::{ESCAPE_RADIUS_SQ, Escape, smooth_mu};

/// Minimum share of samples whose class (escaped or interior) and integer iteration count
/// (± [`MATCH_ITER_TOLERANCE`]) agree with ground truth.
pub const MATCH_MIN_AGREEMENT: f64 = 0.995;
/// Allowed difference of the integer iteration count on escaped samples.
pub const MATCH_ITER_TOLERANCE: u32 = 1;
/// Allowed `|Δμ|` on agreeing escaped samples.
pub const MATCH_MAX_MU_DIFF: f64 = 0.01;
/// A sample is *unstable* when moving its point by `2^STABILITY_SHIFT_LOG2` pixels (≈ 1e-6)
/// changes the ground truth beyond the matching criteria, i.e. its μ varies by more than about
/// 1e4 per pixel: noise at the pixel scale. Such pixels lie in chaotic regions where the orbit
/// wanders near the boundary for hundreds of iterations and amplifies any rounding by 1e14 or
/// more, so no 53-bit method reproduces them, and [`compare`] leaves them out. Glitches, by
/// contrast, spoil smooth (stable) regions and are still caught.
///
/// The fast tiers' rounding acts like a shift of `c` (P2.3 measurements): perturbation about
/// `n · 2⁻⁵³ · d` pixels (`n` iterations, `d` pixels from the reference; 1e-11 for `n` ≈ 2000,
/// `d` ≈ 640), direct `f64` about `2⁻⁵³ · |c| / spacing` per step (3e-8 pixel at spacing 4e-9,
/// where a 2⁻²⁴-pixel shift was too small for one seahorse sample).
pub const STABILITY_SHIFT_LOG2: i32 = -20;
/// Largest share of unstable samples for a comparison to count (more means the view is mostly
/// noise at this resolution and the test proves little). The seahorse point at 1e-30 has 5.5%.
pub const MATCH_MAX_UNSTABLE: f64 = 0.10;

/// Iterates `z ← z² + c` from `z = 0` in the precision of `c` (set it with
/// [`BigComplex::parse`] or [`BigFloat::set_precision`]) and reports the escape like
/// [`crate::escape_time`]: same iteration numbering, bail-out radius and `μ` formula. `|z|²` is
/// converted to `f64` for the bail-out test and for `μ`, which loses nothing that matters.
///
/// Never reports [`Escape::Periodic`]: ground truth proves nothing about the interior.
#[must_use]
pub fn iterate<B: BigFloat>(c: &BigComplex<B>, max_iter: u32) -> Escape {
    let bits = c.re.precision().max(c.im.precision());
    let (mut x, mut y) = (B::with_precision(bits), B::with_precision(bits));
    let (mut x2, mut y2) = (x.clone(), y.clone());
    for n in 1..=max_iter {
        // Same order as `escape_time`: the imaginary part uses the old x.
        y = x.mul(&y).mul_pow2(1).add(&c.im);
        x = x2.sub(&y2).add(&c.re);
        x2 = x.square();
        y2 = y.square();
        let abs_z_sq = x2.to_f64() + y2.to_f64();
        if abs_z_sq > ESCAPE_RADIUS_SQ {
            return Escape::Escaped {
                iter: n,
                mu: smooth_mu(n, abs_z_sq),
            };
        }
    }
    Escape::Interior
}

/// Pixel positions to sample in a `width × height` image: the centers of a `cols × rows` grid
/// of equal cells, then the pixel at the image center (the one closest to the view center).
#[must_use]
pub fn sample_pixels(width: u32, height: u32, cols: u32, rows: u32) -> Vec<(u32, u32)> {
    let mut px: Vec<(u32, u32)> = (0..rows)
        .flat_map(|j| {
            (0..cols).map(move |i| {
                (
                    ((2 * i + 1) * width) / (2 * cols),
                    ((2 * j + 1) * height) / (2 * rows),
                )
            })
        })
        .collect();
    px.push((width / 2, height / 2));
    px
}

/// The default sample set: a 16 × 9 grid plus the center pixel (145 samples).
#[must_use]
pub fn default_sample_pixels(width: u32, height: u32) -> Vec<(u32, u32)> {
    sample_pixels(width, height, 16, 9)
}

/// The point `c` that pixel `(x, y)` samples, in full precision: the pixel's center, with the
/// same mapping as `mellow_render::View::pixel_to_complex` (imaginary axis pointing up).
/// `spacing` is the size of one pixel in the complex plane.
#[must_use]
pub fn pixel_point<B: BigFloat>(
    center: &BigComplex<B>,
    spacing: FloatExp,
    width: u32,
    height: u32,
    (x, y): (u32, u32),
) -> BigComplex<B> {
    let bits = center.re.precision();
    // Half-integers: exact in f64.
    let dx = f64::from(x) + 0.5 - 0.5 * f64::from(width);
    let dy = 0.5 * f64::from(height) - (f64::from(y) + 0.5);
    BigComplex::new(
        center
            .re
            .add(&B::from_floatexp(FloatExp::from_f64(dx) * spacing, bits)),
        center
            .im
            .add(&B::from_floatexp(FloatExp::from_f64(dy) * spacing, bits)),
    )
}

/// The ground truth of one sample point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TruthSample {
    /// The escape of the point itself.
    pub escape: Escape,
    /// `false` if shifting the point by `2^STABILITY_SHIFT_LOG2` pixels changes the escape
    /// beyond the matching criteria (see [`STABILITY_SHIFT_LOG2`]).
    pub stable: bool,
}

/// Ground truth for the point `c` of a pixel of size `spacing`: [`iterate`] at `c`, and at `c`
/// shifted right by `2^STABILITY_SHIFT_LOG2 · spacing` to judge its stability. `c` needs
/// about 20 bits beyond the pixel spacing for the shift to register; the view precision rule
/// gives 64.
#[must_use]
pub fn truth_sample<B: BigFloat>(
    c: &BigComplex<B>,
    spacing: FloatExp,
    max_iter: u32,
) -> TruthSample {
    let escape = iterate(c, max_iter);
    let shift = B::from_floatexp(spacing.mul_pow2(STABILITY_SHIFT_LOG2), c.re.precision());
    let shifted = BigComplex::new(c.re.add(&shift), c.im.clone());
    TruthSample {
        escape,
        stable: agreement(&escape, &iterate(&shifted, max_iter)).is_some(),
    }
}

/// Ground truth for `pixels` of a `width × height` view around `center` with pixel size
/// `spacing` (see [`pixel_point`] and [`truth_sample`]).
#[must_use]
pub fn truth_samples<B: BigFloat>(
    center: &BigComplex<B>,
    spacing: FloatExp,
    (width, height): (u32, u32),
    pixels: &[(u32, u32)],
    max_iter: u32,
) -> Vec<TruthSample> {
    pixels
        .iter()
        .map(|&px| {
            truth_sample(
                &pixel_point(center, spacing, width, height, px),
                spacing,
                max_iter,
            )
        })
        .collect()
}

/// `Some(|Δμ|)` if `a` and `b` agree: same class and, for escapes, iteration counts within
/// [`MATCH_ITER_TOLERANCE`] (`|Δμ|` is 0 for two interior results). [`Escape::Interior`] and
/// [`Escape::Periodic`] are the same class.
fn agreement(a: &Escape, b: &Escape) -> Option<f64> {
    match (a, b) {
        (Escape::Escaped { iter: i, mu: m }, Escape::Escaped { iter: j, mu: n }) => {
            (i.abs_diff(*j) <= MATCH_ITER_TOLERANCE).then(|| (m - n).abs())
        }
        (Escape::Escaped { .. }, _) | (_, Escape::Escaped { .. }) => None,
        _ => Some(0.0),
    }
}

/// How well a fast tier's results agree with ground truth on the same samples.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchReport {
    /// Number of samples.
    pub samples: usize,
    /// Unstable samples (see [`STABILITY_SHIFT_LOG2`]), left out of the comparison.
    pub unstable: usize,
    /// Stable samples with the same class and an iteration count within
    /// [`MATCH_ITER_TOLERANCE`].
    pub agreeing: usize,
    /// Largest `|Δμ|` over agreeing escaped samples (0 if there are none).
    pub max_mu_diff: f64,
    /// Indices of the disagreeing samples.
    pub disagreeing: Vec<usize>,
}

impl MatchReport {
    /// Share of agreeing samples among the stable ones (1 if there are none).
    #[must_use]
    pub fn agreement(&self) -> f64 {
        share(self.agreeing, self.samples - self.unstable, 1.0)
    }

    /// `true` if the tier matches: enough agreement, a small `|Δμ|`, and few unstable samples.
    #[must_use]
    pub fn passes(&self) -> bool {
        self.agreement() >= MATCH_MIN_AGREEMENT
            && self.max_mu_diff < MATCH_MAX_MU_DIFF
            && share(self.unstable, self.samples, 0.0) <= MATCH_MAX_UNSTABLE
    }
}

/// `part / whole`, or `empty` when `whole` is 0.
fn share(part: usize, whole: usize, empty: f64) -> f64 {
    if whole == 0 {
        return empty;
    }
    // Sample counts are small; no precision is lost.
    #[allow(clippy::cast_precision_loss)]
    let s = part as f64 / whole as f64;
    s
}

/// Compares `tested` with ground truth `truth` sample by sample, skipping unstable samples.
///
/// # Panics
/// If the slices differ in length.
#[must_use]
pub fn compare(truth: &[TruthSample], tested: &[Escape]) -> MatchReport {
    assert_eq!(truth.len(), tested.len(), "sample counts differ");
    let mut report = MatchReport {
        samples: truth.len(),
        unstable: 0,
        agreeing: 0,
        max_mu_diff: 0.0,
        disagreeing: Vec::new(),
    };
    for (i, (t, x)) in truth.iter().zip(tested).enumerate() {
        if !t.stable {
            report.unstable += 1;
            continue;
        }
        if let Some(d) = agreement(&t.escape, x) {
            report.agreeing += 1;
            report.max_mu_diff = report.max_mu_diff.max(d);
        } else {
            report.disagreeing.push(i);
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::escape_time;
    use mellow_math::{Big, DashuFloat};

    fn point(re: &str, im: &str, bits: u32) -> BigComplex<Big> {
        BigComplex::parse(re, im, bits).unwrap()
    }

    #[test]
    fn matches_f64_on_shallow_points() {
        // The home view at 160×90, sampled on the default grid, at 128 bits.
        let (w, h) = (160, 90);
        let spacing = FloatExp::from_f64(3.0 / f64::from(h));
        let center = point("-0.75", "0", 128);
        let pixels = default_sample_pixels(w, h);
        let mut truth = Vec::new();
        let mut fast = Vec::new();
        for &px in &pixels {
            let c = pixel_point(&center, spacing, w, h, px);
            truth.push(truth_sample(&c, spacing, 1000));
            let (re, im) = c.to_floatexp().to_f64();
            fast.push(escape_time(re, im, 1000));
        }
        let report = compare(&truth, &fast);
        assert!(report.passes(), "{report:?}");
        // f64 rounding, amplified along orbits near the boundary, moves μ by about 1e-6 here:
        // far below the 0.01 criterion.
        assert!(report.max_mu_diff < 1e-4, "{report:?}");
        assert!(truth.iter().any(|t| t.escape.is_interior()));
        assert!(truth.iter().any(|t| !t.escape.is_interior()));
        // One sample sits on a filament where μ moves by > 0.01 within 1e-6 pixel.
        assert!(report.unstable <= 1, "{report:?}");
    }

    #[test]
    fn pixel_point_matches_view_mapping() {
        // Mirrors `View::pixel_to_complex` for a 4×2 image at spacing 0.5 around (1, 2).
        let center = point("1", "2", 128);
        let s = FloatExp::from_f64(0.5);
        let c = pixel_point(&center, s, 4, 2, (0, 0)).to_floatexp().to_f64();
        assert_eq!(c, (1.0 - 1.5 * 0.5, 2.0 + 0.5 * 0.5));
        let c = pixel_point(&center, s, 4, 2, (3, 1)).to_floatexp().to_f64();
        assert_eq!(c, (1.0 + 1.5 * 0.5, 2.0 - 0.5 * 0.5));
        // A spacing far below f64 still moves the point.
        let deep: FloatExp = "1e-500".parse().unwrap();
        let center = point("-1.5", "0", 2048);
        let d = pixel_point(&center, deep, 4, 2, (3, 1)).re.sub(&center.re);
        assert!((d.to_floatexp() / deep).to_f64() - 1.5 < 1e-12);
    }

    #[test]
    fn sample_grid_layout() {
        let px = sample_pixels(1280, 720, 16, 9);
        assert_eq!(px.len(), 145);
        assert_eq!(px[0], (40, 40));
        assert_eq!(px[143], (1240, 680));
        assert_eq!(px[144], (640, 360));
        assert!(px.iter().all(|&(x, y)| x < 1280 && y < 720));
    }

    #[test]
    fn known_points() {
        // c = −2: 0 → −2 → 2 → 2 → … stays at 2 forever (the tip of the set).
        assert_eq!(iterate(&point("-2", "0", 256), 10_000), Escape::Interior);
        // c = i: 0 → i → −1+i → −i → −1+i → … a 2-cycle (Misiurewicz point).
        assert_eq!(iterate(&point("0", "1", 256), 10_000), Escape::Interior);
        // c = 1/4 is the cusp: the orbit creeps towards 1/2 and never escapes.
        assert_eq!(iterate(&point("0.25", "0", 256), 20_000), Escape::Interior);
        // Just outside the cusp, c = 1/4 + ε escapes after about π/√ε iterations.
        let eps = 1e-8_f64;
        let Escape::Escaped { iter, .. } = iterate(&point("0.25000001", "0", 256), 100_000) else {
            panic!("1/4 + 1e-8 must escape");
        };
        let ratio = f64::from(iter) * eps.sqrt() / std::f64::consts::PI;
        assert!((ratio - 1.0).abs() < 0.01, "iter {iter}, ratio {ratio}");
        // Just outside the tip, c = −2 − 1e-30 escapes, which f64 cannot see (−2 − 1e-30
        // rounds to −2). Near z = 2 the offset grows 4× per step: log₄(1e30) ≈ 50 steps.
        let tip = point("-2.000000000000000000000000000001", "0", 256);
        let Escape::Escaped { iter, .. } = iterate(&tip, 10_000) else {
            panic!("−2 − 1e-30 must escape");
        };
        assert!((45..60).contains(&iter), "iter {iter}");
        assert_eq!(escape_time(-2.0 - 1e-30, 0.0, 10_000), Escape::Interior);
    }

    #[test]
    fn backends_give_the_same_ground_truth() {
        let re = "-0.743643887037158704752191506114774";
        let im = "0.131825904205311970493132056385139";
        let a = iterate(&BigComplex::<Big>::parse(re, im, 256).unwrap(), 50_000);
        let b = iterate(
            &BigComplex::<DashuFloat>::parse(re, im, 256).unwrap(),
            50_000,
        );
        assert_eq!(a, b);
    }

    #[test]
    fn compare_rules() {
        let esc = |iter, mu| Escape::Escaped { iter, mu };
        let stable = |escape| TruthSample {
            escape,
            stable: true,
        };
        let truth = [
            stable(esc(10, 10.5)),
            stable(esc(20, 20.2)),
            stable(Escape::Interior),
            stable(esc(5, 5.0)),
        ];
        let tested = [
            esc(11, 10.505),
            esc(20, 20.2),
            Escape::Periodic { iter: 3 },
            Escape::Interior,
        ];
        let r = compare(&truth, &tested);
        assert_eq!(
            (r.samples, r.agreeing, r.unstable, r.disagreeing.clone()),
            (4, 3, 0, vec![3])
        );
        assert!((r.max_mu_diff - 0.005).abs() < 1e-12);
        assert!(!r.passes());
        let escapes: Vec<Escape> = truth.iter().map(|t| t.escape).collect();
        assert!(compare(&truth, &escapes).passes());
        assert!(compare(&[], &[]).passes());

        // An unstable sample is skipped, but too many of them fail the comparison.
        let mut shaky = truth;
        shaky[3].stable = false;
        let r = compare(&shaky, &tested);
        assert_eq!((r.agreeing, r.unstable), (3, 1));
        assert!((r.agreement() - 1.0).abs() < 1e-12);
        assert!(!r.passes(), "1 of 4 unstable is above the limit");
        const { assert!(MATCH_MAX_UNSTABLE < 0.25) };
        let mut many = vec![stable(esc(5, 5.0)); 100];
        many[0].stable = false;
        let tested = vec![esc(5, 5.0); 100];
        assert!(compare(&many, &tested).passes());
    }

    #[test]
    fn chaotic_sample_is_unstable() {
        // Sample 64 of the default grid of a 64×36 view at spacing 1e-20 around P: its orbit
        // lingers ~900 iterations near the boundary after leaving the reference, and a shift
        // of 2^-20 pixel changes μ by far more than 0.01. A smooth neighbor stays stable.
        let s: FloatExp = "1e-20".parse().unwrap();
        let center = point(
            "-0.743643887037158704752191506114774",
            "0.131825904205311970493132056385139",
            192,
        );
        let px = default_sample_pixels(64, 36);
        let t = truth_samples(&center, s, (64, 36), &[px[64], px[0]], 20_000);
        assert!(!t[0].stable, "{t:?}");
        assert!(t[1].stable, "{t:?}");
    }

    /// Timing of the P2.2 verify item. Run with
    /// `cargo test --release -p mellow-fractal ground_truth_speed -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing report, run on demand in release"]
    fn ground_truth_speed() {
        let steps = 100_000;
        for (name, re, im) in [
            ("c = i", "0", "1"),
            (
                "cardioid point",
                "-0.4999999999999999999999999999123",
                "0.50000000000000004567",
            ),
        ] {
            let c = point(re, im, 4096);
            let t = std::time::Instant::now();
            let r = iterate(&c, steps);
            eprintln!(
                "{name}: {steps} steps at 4096 bits in {:.2?} ({r:?})",
                t.elapsed()
            );
        }
    }
}
