//! Perturbation with rebasing: each pixel iterates only its deviation `δz` from a reference
//! orbit, in low precision, and jumps back to the start of the reference when its own orbit
//! comes closer to 0 than to the reference (Zhuoran 2021). One reference serves the whole
//! image; no glitch detection is needed.
//!
//! See `documentation/architecture.md` §3.2–3.3.

use mellow_math::{F64Complex, FloatExpComplex};

use crate::escape::{ESCAPE_RADIUS_SQ, Escape, smooth_mu};
use crate::orbit::ReferenceOrbit;

/// A complex number type for perturbation deltas: [`F64Complex`] while the pixel spacing is in
/// the `f64` range, [`FloatExpComplex`] below it. [`perturb`] is generic over it, so each type
/// gets its own monomorphized loop.
pub trait Delta: Copy + Send + Sync + 'static {
    /// Short name for logs and test messages.
    const NAME: &'static str;

    /// The reference iterates in this type.
    fn reference(orbit: &ReferenceOrbit) -> &[Self];

    /// Converts a pixel offset `δc` (rounding to `f64` saturates, see
    /// [`mellow_math::FloatExp::to_f64`]).
    fn from_floatexp(d: FloatExpComplex) -> Self;

    /// The value 0.
    fn zero() -> Self;

    /// One perturbation step `(2·Z + δz)·δz + δc`, which equals `2·Z·δz + δz² + δc`.
    #[must_use]
    fn step(self, z_ref: Self, dc: Self) -> Self;

    /// `self + rhs`.
    #[must_use]
    fn add(self, rhs: Self) -> Self;

    /// `|self|²` as `f64` (for the escape test and `μ`; saturates like `to_f64`).
    fn norm_sqr_f64(self) -> f64;

    /// `|self| < |other|`, exactly in the type's own range.
    fn smaller_than(self, other: Self) -> bool;
}

impl Delta for F64Complex {
    const NAME: &'static str = "f64";

    fn reference(orbit: &ReferenceOrbit) -> &[Self] {
        orbit.as_f64()
    }

    fn from_floatexp(d: FloatExpComplex) -> Self {
        Self::from(d)
    }

    fn zero() -> Self {
        Self::ZERO
    }

    #[inline]
    fn step(self, z_ref: Self, dc: Self) -> Self {
        let a = F64Complex::new(2.0 * z_ref.re + self.re, 2.0 * z_ref.im + self.im);
        a * self + dc
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }

    #[inline]
    fn norm_sqr_f64(self) -> f64 {
        self.norm_sqr()
    }

    #[inline]
    fn smaller_than(self, other: Self) -> bool {
        self.norm_sqr() < other.norm_sqr()
    }
}

impl Delta for FloatExpComplex {
    const NAME: &'static str = "floatexp";

    fn reference(orbit: &ReferenceOrbit) -> &[Self] {
        orbit.as_floatexp()
    }

    fn from_floatexp(d: FloatExpComplex) -> Self {
        d
    }

    fn zero() -> Self {
        Self::ZERO
    }

    #[inline]
    fn step(self, z_ref: Self, dc: Self) -> Self {
        let a = FloatExpComplex::new(z_ref.re.mul_pow2(1), z_ref.im.mul_pow2(1)) + self;
        a * self + dc
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }

    #[inline]
    fn norm_sqr_f64(self) -> f64 {
        self.norm_sqr().to_f64()
    }

    #[inline]
    fn smaller_than(self, other: Self) -> bool {
        self.norm_sqr() < other.norm_sqr()
    }
}

/// Iterates the pixel `c = C + δc` around the reference orbit `reference` (of `C`) for at most
/// `max_iter` steps and reports the escape like [`crate::escape_time`]: same iteration
/// numbering, bail-out radius and `μ`.
///
/// Rebasing (§3.3): after each step, if `|Z_m + δz| < |δz|`, or `Z_m` is the last stored
/// iterate, the pixel continues from the start of the reference with `δz := Z_m + δz`. The
/// global iteration count `n` keeps running; only the reference index `m` restarts.
///
/// Never reports [`Escape::Periodic`] (no interior checks yet).
///
/// # Panics
/// If `reference` holds fewer than 2 iterates ([`crate::orbit::reference`] always stores 2).
#[must_use]
pub fn perturb<D: Delta>(reference: &[D], dc: D, max_iter: u32) -> Escape {
    assert!(reference.len() >= 2, "a reference orbit has Z_0 and Z_1");
    let last = reference.len() - 1;
    let mut dz = D::zero();
    let mut m = 0;
    for n in 1..=max_iter {
        dz = dz.step(reference[m], dc);
        m += 1;
        let z = reference[m].add(dz);
        let abs_z_sq = z.norm_sqr_f64();
        if abs_z_sq > ESCAPE_RADIUS_SQ {
            return Escape::Escaped {
                iter: n,
                mu: smooth_mu(n, abs_z_sq),
            };
        }
        if m == last || z.smaller_than(dz) {
            dz = z;
            m = 0;
        }
    }
    Escape::Interior
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::escape_time;
    use crate::ground_truth::{TruthSample, compare, default_sample_pixels, truth_samples};
    use crate::orbit::reference;
    use mellow_math::{Big, BigComplex, FloatExp};

    /// Renders the default samples of a `w × h` view around `center` with spacing `s` by
    /// perturbation in `D`, and by ground truth.
    fn samples<D: Delta>(
        center: &BigComplex<Big>,
        s: FloatExp,
        (w, h): (u32, u32),
        max_iter: u32,
    ) -> (Vec<TruthSample>, Vec<Escape>) {
        let orbit = reference(center, max_iter, || false).unwrap();
        let pixels = default_sample_pixels(w, h);
        let truth = truth_samples(center, s, (w, h), &pixels, max_iter);
        let mut fast = Vec::new();
        for (x, y) in pixels {
            let dx = FloatExp::from_f64(f64::from(x) + 0.5 - 0.5 * f64::from(w)) * s;
            let dy = FloatExp::from_f64(0.5 * f64::from(h) - (f64::from(y) + 0.5)) * s;
            let dc = D::from_floatexp(FloatExpComplex::new(dx, dy));
            fast.push(perturb(D::reference(&orbit), dc, max_iter));
        }
        (truth, fast)
    }

    fn check<D: Delta>(re: &str, im: &str, s: &str, max_iter: u32) {
        let s: FloatExp = s.parse().unwrap();
        let bits = mellow_math::precision_for_spacing(s);
        let center = BigComplex::parse(re, im, bits).unwrap();
        let (truth, fast) = samples::<D>(&center, s, (64, 36), max_iter);
        let report = compare(&truth, &fast);
        assert!(
            report.passes(),
            "{} at ({re}, {im}) s {s}: {report:?}",
            D::NAME
        );
        assert!(
            truth.iter().any(|t| !t.escape.is_interior()),
            "no escapes: weak test"
        );
    }

    #[test]
    fn shallow_perturbation_matches_direct_f64() {
        // Home view: the reference (−0.75, 0) is interior, so escaping pixels rebase often.
        let orbit = reference(
            &BigComplex::<Big>::parse("-0.75", "0", 128).unwrap(),
            500,
            || false,
        )
        .unwrap();
        for (x, y) in [(-1.0, 0.5), (0.3, 0.6), (-2.0, 0.01), (0.26, 0.0)] {
            let dc = F64Complex::new(x + 0.75, y);
            let a = perturb(F64Complex::reference(&orbit), dc, 500);
            let b = escape_time(x, y, 500);
            match (a, b) {
                (Escape::Escaped { iter: i, mu: m }, Escape::Escaped { iter: j, mu: n }) => {
                    assert!(i.abs_diff(j) <= 1 && (m - n).abs() < 1e-6, "{a:?} {b:?}");
                }
                _ => assert_eq!(a, b, "({x}, {y})"),
            }
        }
    }

    #[test]
    fn f64_deltas_match_ground_truth() {
        // Seahorse valley at spacing 1e-20, and the c = i Misiurewicz point at 1e-50.
        check::<F64Complex>(
            "-0.743643887037158704752191506114774",
            "0.131825904205311970493132056385139",
            "1e-20",
            20_000,
        );
        check::<F64Complex>("0", "1", "1e-50", 5000);
    }

    #[test]
    fn floatexp_deltas_match_ground_truth() {
        check::<FloatExpComplex>("0", "1", "1e-50", 5000);
        check::<FloatExpComplex>("0", "1", "1e-400", 5000);
    }

    #[test]
    fn f64_deltas_fail_below_their_range() {
        // At spacing 1e-330 the pixel offsets underflow to 0 in f64: every pixel becomes the
        // reference point and the image is flat. FloatExp still resolves it.
        let s: FloatExp = "1e-330".parse().unwrap();
        let center =
            BigComplex::<Big>::parse("0", "1", mellow_math::precision_for_spacing(s)).unwrap();
        let (_, fast) = samples::<F64Complex>(&center, s, (16, 9), 3000);
        assert!(fast.iter().all(|e| *e == fast[0]));
    }

    #[test]
    #[should_panic(expected = "Z_0 and Z_1")]
    fn short_reference_panics() {
        let _ = perturb(&[F64Complex::ZERO], F64Complex::ZERO, 10);
    }
}
