//! Reference orbits: one point `C` iterated in arbitrary precision, stored in low precision for
//! the perturbation of every pixel around it.
//!
//! See `documentation/architecture.md` §3.2.

use mellow_math::{BigComplex, BigFloat, F64Complex, FloatExpComplex};

use crate::escape::ESCAPE_RADIUS_SQ;

/// The reference loop polls for cancellation once per this many iterations.
const CANCEL_POLL_INTERVAL: u32 = 1024;

/// The iterates `Z_0 = 0, Z_1 = C, Z_2 = C² + C, …` of a reference point `C`, computed in
/// arbitrary precision and rounded to the two delta types the pixels use.
///
/// The orbit ends at the first iterate outside the escape radius (that iterate is stored), or
/// after `max_iter` steps. It always holds at least `Z_0` and `Z_1`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceOrbit {
    f64: Vec<F64Complex>,
    floatexp: Vec<FloatExpComplex>,
    escaped: bool,
}

impl ReferenceOrbit {
    /// Number of stored iterates, `Z_0` included (≥ 2).
    #[must_use]
    pub fn len(&self) -> usize {
        self.f64.len()
    }

    /// Always `false`: an orbit holds at least `Z_0` and `Z_1`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.f64.is_empty()
    }

    /// `true` if the reference point escaped (the last stored iterate lies outside the escape
    /// radius); `false` if it stayed inside for all `max_iter` steps.
    #[must_use]
    pub fn escaped(&self) -> bool {
        self.escaped
    }

    /// The iterates rounded to `f64` (tiny values flush towards 0; fine where the pixel deltas
    /// are themselves in the `f64` range).
    #[must_use]
    pub fn as_f64(&self) -> &[F64Complex] {
        &self.f64
    }

    /// The iterates as [`FloatExp`](mellow_math::FloatExp) (53-bit mantissa, unlimited range).
    #[must_use]
    pub fn as_floatexp(&self) -> &[FloatExpComplex] {
        &self.floatexp
    }
}

/// Iterates the reference point `c` in its own precision (set it from the view, see
/// [`mellow_math::precision_for_spacing`]) for at most `max_iter` steps (at least 1).
///
/// Polls `cancelled` every 1024 steps and returns `None` once it reports `true`: a deep orbit
/// can take seconds.
#[must_use]
pub fn reference<B: BigFloat>(
    c: &BigComplex<B>,
    max_iter: u32,
    cancelled: impl Fn() -> bool,
) -> Option<ReferenceOrbit> {
    let bits = c.re.precision().max(c.im.precision());
    let capacity = usize::try_from(max_iter).unwrap_or(usize::MAX).min(1 << 20) + 1;
    let mut orbit = ReferenceOrbit {
        f64: Vec::with_capacity(capacity),
        floatexp: Vec::with_capacity(capacity),
        escaped: false,
    };
    let mut z = BigComplex::<B>::zero(bits);
    orbit.push(FloatExpComplex::ZERO);
    for n in 1..=max_iter.max(1) {
        if n % CANCEL_POLL_INTERVAL == 0 && cancelled() {
            return None;
        }
        z = z.sqr_add(c);
        let zf = z.to_floatexp();
        orbit.push(zf);
        if zf.norm_sqr().to_f64() > ESCAPE_RADIUS_SQ {
            orbit.escaped = true;
            break;
        }
    }
    Some(orbit)
}

impl ReferenceOrbit {
    fn push(&mut self, z: FloatExpComplex) {
        self.f64.push(F64Complex::from(z));
        self.floatexp.push(z);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mellow_math::Big;

    fn point(re: &str, im: &str) -> BigComplex<Big> {
        BigComplex::parse(re, im, 256).unwrap()
    }

    #[test]
    fn escaping_reference_stops_after_the_escape() {
        // c = 1: 0, 1, 2, 5, 26, 677 (escapes at n = 5).
        let orbit = reference(&point("1", "0"), 100, || false).unwrap();
        let re: Vec<f64> = orbit.as_f64().iter().map(|z| z.re).collect();
        assert_eq!(re, [0.0, 1.0, 2.0, 5.0, 26.0, 677.0]);
        assert!(orbit.escaped());
        assert_eq!(orbit.len(), 6);
        assert_eq!(orbit.as_floatexp()[5].re.to_f64(), 677.0);
    }

    #[test]
    fn bounded_reference_runs_to_max_iter() {
        // c = i: 0, i, −1+i, −i, −1+i, … (preperiodic).
        let orbit = reference(&point("0", "1"), 50, || false).unwrap();
        assert!(!orbit.escaped());
        assert_eq!(orbit.len(), 51);
        assert_eq!(orbit.as_f64()[3], F64Complex::new(0.0, -1.0));
        assert_eq!(orbit.as_f64()[50], F64Complex::new(-1.0, 1.0));
        // At least Z_0 and Z_1, even for max_iter 0.
        let short = reference(&point("0", "1"), 0, || false).unwrap();
        assert_eq!(short.len(), 2);
        assert!(!short.is_empty());
    }

    #[test]
    fn reference_can_be_cancelled() {
        assert!(reference(&point("0", "0"), 1_000_000, || true).is_none());
        // Short orbits finish before the first poll.
        assert!(reference(&point("0", "0"), 1000, || true).is_some());
    }

    #[test]
    fn tiny_iterates_keep_their_range_in_floatexp() {
        // c = 1e-400: Z_1 = c underflows in f64 but not in FloatExp.
        let orbit = reference(&point("1e-400", "0"), 3, || false).unwrap();
        assert_eq!(orbit.as_f64()[1].re, 0.0);
        let l = orbit.as_floatexp()[1].re.log2();
        assert!((l + 400.0 * 10f64.log2()).abs() < 1e-9, "{l}");
    }
}
