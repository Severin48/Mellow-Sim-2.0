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
/// A plain orbit ([`reference`]) ends at the first iterate outside the escape radius (that
/// iterate is stored), or after `max_iter` steps. A periodic orbit ([`periodic_reference`])
/// holds one period `Z_0 … Z_P` of a nucleus with `Z_P = Z_0 = 0`, so pixels can run around it
/// cyclically. Either holds at least `Z_0` and `Z_1`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceOrbit {
    f64: Vec<F64Complex>,
    floatexp: Vec<FloatExpComplex>,
    escaped: bool,
    period: Option<u32>,
}

impl ReferenceOrbit {
    /// An orbit holding only `Z_0 = 0`, with room for `capacity` iterates.
    fn start(capacity: usize) -> Self {
        let mut orbit = Self {
            f64: Vec::with_capacity(capacity),
            floatexp: Vec::with_capacity(capacity),
            escaped: false,
            period: None,
        };
        orbit.push(FloatExpComplex::ZERO);
        orbit
    }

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
    /// radius); `false` if it stayed inside for all `max_iter` steps, or is periodic.
    #[must_use]
    pub fn escaped(&self) -> bool {
        self.escaped
    }

    /// The period `P` of a periodic orbit (then `len() = P + 1` and the last iterate is 0).
    #[must_use]
    pub fn period(&self) -> Option<u32> {
        self.period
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

    /// `true` if [`ReferenceOrbit::extend`] can add iterates: the orbit is neither escaped nor
    /// periodic and holds fewer than `max_iter + 1` iterates.
    #[must_use]
    pub fn can_extend_to(&self, max_iter: u32) -> bool {
        !self.escaped && self.period.is_none() && self.len() <= max_iter as usize
    }

    /// Continues a plain orbit of `c` to `max_iter` steps (or its escape). `z` is the last
    /// stored iterate in arbitrary precision, which the caller keeps between calls (it is
    /// updated here). Does nothing for escaped or periodic orbits.
    ///
    /// Polls `cancelled` every 1024 steps and returns `false` once it reports `true`; the orbit
    /// and `z` then stay consistent with each other, just shorter.
    pub fn extend<B: BigFloat>(
        &mut self,
        c: &BigComplex<B>,
        z: &mut BigComplex<B>,
        max_iter: u32,
        cancelled: impl Fn() -> bool,
    ) -> bool {
        if self.escaped || self.period.is_some() {
            return true;
        }
        // `len` ≤ u32::MAX + 1: the loop below never pushes beyond max_iter + 1 iterates.
        let first = u32::try_from(self.len()).unwrap_or(u32::MAX);
        for n in first..=max_iter.max(1) {
            if n.is_multiple_of(CANCEL_POLL_INTERVAL) && cancelled() {
                return false;
            }
            *z = z.sqr_add(c);
            let zf = z.to_floatexp();
            self.push(zf);
            if zf.norm_sqr().to_f64() > ESCAPE_RADIUS_SQ {
                self.escaped = true;
                break;
            }
        }
        true
    }

    fn push(&mut self, z: FloatExpComplex) {
        self.f64.push(F64Complex::from(z));
        self.floatexp.push(z);
    }
}

/// Precision of a reference point: the larger of its two parts.
fn bits_of<B: BigFloat>(c: &BigComplex<B>) -> u32 {
    c.re.precision().max(c.im.precision())
}

/// Iterates the reference point `c` in its own precision (set it from the view, see
/// [`mellow_math::precision_for_spacing`]) for at most `max_iter` steps (at least 1).
///
/// Polls `cancelled` every 1024 steps and returns `None` once it reports `true`: a deep orbit
/// can take seconds. To continue it later, use [`reference_resumable`].
#[must_use]
pub fn reference<B: BigFloat>(
    c: &BigComplex<B>,
    max_iter: u32,
    cancelled: impl Fn() -> bool,
) -> Option<ReferenceOrbit> {
    reference_resumable(c, max_iter, cancelled).map(|(orbit, _)| orbit)
}

/// Like [`reference`], and also returns the last iterate in arbitrary precision, which
/// [`ReferenceOrbit::extend`] needs to continue the orbit when `max_iter` grows.
#[must_use]
pub fn reference_resumable<B: BigFloat>(
    c: &BigComplex<B>,
    max_iter: u32,
    cancelled: impl Fn() -> bool,
) -> Option<(ReferenceOrbit, BigComplex<B>)> {
    let capacity = usize::try_from(max_iter).unwrap_or(usize::MAX).min(1 << 20) + 1;
    let mut orbit = ReferenceOrbit::start(capacity);
    let mut z = BigComplex::<B>::zero(bits_of(c));
    orbit
        .extend(c, &mut z, max_iter, cancelled)
        .then_some((orbit, z))
}

/// The orbit of a nucleus `c` of period `period` (≥ 1): `Z_0 … Z_{P−1}` iterated in the
/// precision of `c`, then `Z_P` set to exactly 0, which a nucleus reaches in exact arithmetic.
/// Pixels run around it cyclically ([`crate::perturb`] treats the last iterate like `Z_0`), so
/// it serves any `max_iter` and never escapes.
///
/// Returns `None` if `cancelled` reports `true` (polled every 1024 steps) or the orbit escapes,
/// i.e. `c` is not a nucleus.
#[must_use]
pub fn periodic_reference<B: BigFloat>(
    c: &BigComplex<B>,
    period: u32,
    cancelled: impl Fn() -> bool,
) -> Option<ReferenceOrbit> {
    let period = period.max(1);
    let capacity = usize::try_from(period).unwrap_or(usize::MAX) + 1;
    let mut orbit = ReferenceOrbit::start(capacity);
    let mut z = BigComplex::<B>::zero(bits_of(c));
    for n in 1..period {
        if n.is_multiple_of(CANCEL_POLL_INTERVAL) && cancelled() {
            return None;
        }
        z = z.sqr_add(c);
        let zf = z.to_floatexp();
        if zf.norm_sqr().to_f64() > ESCAPE_RADIUS_SQ {
            return None;
        }
        orbit.push(zf);
    }
    orbit.push(FloatExpComplex::ZERO);
    orbit.period = Some(period);
    Some(orbit)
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
    fn extending_continues_the_same_orbit() {
        let c = point("-0.5", "0.3");
        let full = reference(&c, 300, || false).unwrap();
        let (mut orbit, mut z) = reference_resumable(&c, 100, || false).unwrap();
        assert_eq!(orbit.len(), 101);
        assert!(orbit.can_extend_to(300) && !orbit.can_extend_to(100));
        assert!(orbit.extend(&c, &mut z, 300, || false));
        assert_eq!(orbit, full);
        // Escaped orbits stay as they are.
        let (mut esc, mut z) = reference_resumable(&point("1", "0"), 100, || false).unwrap();
        assert!(!esc.can_extend_to(1000));
        assert!(esc.extend(&point("1", "0"), &mut z, 1000, || false));
        assert_eq!(esc.len(), 6);
        // Cancelled extensions stop early but stay consistent.
        let (mut part, mut z) = reference_resumable(&c, 10, || false).unwrap();
        assert!(!part.extend(&c, &mut z, 5000, || true));
        assert_eq!(part.len(), 1024);
        assert!(part.extend(&c, &mut z, 300, || false));
        assert_eq!(part.as_f64()[..301], full.as_f64()[..]);
    }

    #[test]
    fn periodic_reference_closes_its_cycle() {
        // c = −1 is the period-2 nucleus: 0, −1, 0.
        let orbit = periodic_reference(&point("-1", "0"), 2, || false).unwrap();
        assert_eq!(
            orbit.as_f64(),
            [
                F64Complex::ZERO,
                F64Complex::new(-1.0, 0.0),
                F64Complex::ZERO
            ]
        );
        assert_eq!((orbit.period(), orbit.escaped()), (Some(2), false));
        assert!(!orbit.can_extend_to(1_000_000));
        // Period 1: just Z_0 and Z_1 = 0.
        let one = periodic_reference(&point("0", "0"), 1, || false).unwrap();
        assert_eq!(one.len(), 2);
        // An escaping point is no nucleus.
        assert!(periodic_reference(&point("1", "0"), 10, || false).is_none());
        assert!(periodic_reference(&point("-1", "0"), 5000, || true).is_none());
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
