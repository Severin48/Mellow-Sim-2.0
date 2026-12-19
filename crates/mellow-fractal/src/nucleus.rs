//! Period detection and nucleus finding: the center of the lowest-period minibrot near a view,
//! which makes a better reference than the view center (it never escapes, and one period of
//! its orbit serves any iteration count).
//!
//! See `documentation/architecture.md` §3.5.

use mellow_math::{BigComplex, BigFloat, FloatExp, FloatExpComplex};

use crate::escape::ESCAPE_RADIUS_SQ;

/// Loops poll for cancellation once per this many iterations.
const CANCEL_POLL_INTERVAL: u32 = 1024;

/// Most Newton steps [`newton_nucleus`] takes before giving up. Convergence is quadratic once
/// close, so a nucleus inside the ball usually needs 5–15.
pub const NEWTON_MAX_STEPS: u32 = 64;

/// A search was cancelled through its `cancelled` callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

/// A periodic nucleus `c` (`z_P(c) = 0`) found by [`find_nucleus`].
#[derive(Debug, Clone, PartialEq)]
pub struct Nucleus<B> {
    /// The nucleus, in the precision of the search.
    pub c: BigComplex<B>,
    /// Its period `P`.
    pub period: u32,
    /// Newton steps taken.
    pub newton_steps: u32,
}

/// Ball period detection (Munafo, Heiland-Allen): iterates the center `c` of a disk of
/// `radius` together with a bound `r_n` on how far the iterates of the disk's other points
/// lie from `z_n`, `r_{n+1} = (2·|z_n| + r_n)·r_n + radius`. The first `n` whose ball contains
/// 0 is the period of the lowest-period nucleus that probably lies in the disk.
///
/// Returns `Ok(None)` if the center escapes or no ball contains 0 within `max_iter` steps.
///
/// # Errors
/// [`Cancelled`] if `cancelled` reports `true` (polled every 1024 steps).
pub fn ball_period<B: BigFloat>(
    c: &BigComplex<B>,
    radius: FloatExp,
    max_iter: u32,
    cancelled: impl Fn() -> bool,
) -> Result<Option<u32>, Cancelled> {
    let bits = c.re.precision().max(c.im.precision());
    let radius = radius.abs();
    let mut z = BigComplex::<B>::zero(bits);
    let mut zf = FloatExpComplex::ZERO;
    let mut r = FloatExp::ZERO;
    for n in 1..=max_iter {
        if n.is_multiple_of(CANCEL_POLL_INTERVAL) && cancelled() {
            return Err(Cancelled);
        }
        r = (zf.norm().mul_pow2(1) + r) * r + radius;
        z = z.sqr_add(c);
        zf = z.to_floatexp();
        let abs_sq = zf.norm_sqr();
        if abs_sq.to_f64() > ESCAPE_RADIUS_SQ {
            return Ok(None);
        }
        if abs_sq < r.sqr() {
            return Ok(Some(n));
        }
    }
    Ok(None)
}

/// Newton's method for a nucleus of period `period` from the start `c0`:
/// `c ← c − z_P(c) / z'_P(c)` with `z' = dz/dc` (`z'_{n+1} = 2·z_n·z'_n + 1`). The orbit runs
/// in the precision of `c0`; the derivative and the step in [`FloatExp`], which is enough:
/// each step is accurate to 53 bits relative to its own size.
///
/// Stops when a step is at most `tolerance` (absolute), and returns the nucleus with the
/// number of steps. Returns `Ok(None)` if it does not converge within [`NEWTON_MAX_STEPS`], or
/// an orbit escapes on the way (the start was too far from any nucleus of that period).
///
/// # Errors
/// [`Cancelled`] if `cancelled` reports `true` (polled every 1024 orbit steps).
pub fn newton_nucleus<B: BigFloat>(
    c0: &BigComplex<B>,
    period: u32,
    tolerance: FloatExp,
    cancelled: impl Fn() -> bool,
) -> Result<Option<(BigComplex<B>, u32)>, Cancelled> {
    let bits = c0.re.precision().max(c0.im.precision());
    let one = FloatExpComplex::new(FloatExp::ONE, FloatExp::ZERO);
    let mut c = c0.clone();
    let mut polls = 0u32;
    for step in 1..=NEWTON_MAX_STEPS {
        let mut z = BigComplex::<B>::zero(bits);
        let mut zf = FloatExpComplex::ZERO;
        let mut dz = FloatExpComplex::ZERO;
        for _ in 0..period.max(1) {
            polls += 1;
            if polls.is_multiple_of(CANCEL_POLL_INTERVAL) && cancelled() {
                return Err(Cancelled);
            }
            dz = (zf * dz).scale(FloatExp::from_f64(2.0)) + one;
            z = z.sqr_add(&c);
            zf = z.to_floatexp();
            if zf.norm_sqr().to_f64() > ESCAPE_RADIUS_SQ {
                return Ok(None);
            }
        }
        let delta = zf / dz;
        let size = delta.norm();
        if !size.mantissa().is_finite() {
            return Ok(None);
        }
        c = c.sub(&BigComplex::from_floatexp(delta, bits));
        if size <= tolerance {
            return Ok(Some((c, step)));
        }
    }
    Ok(None)
}

/// The lowest-period nucleus in or near the disk of `radius` around `center`:
/// [`ball_period`], then [`newton_nucleus`] from the center to full precision (steps below
/// `2^-(bits − 16)`, `bits` being the precision of `center`).
///
/// The result may lie outside the disk (Newton can run to a neighbor of the same period);
/// callers decide whether it is close enough to serve their view.
///
/// # Errors
/// [`Cancelled`] if `cancelled` reports `true`.
pub fn find_nucleus<B: BigFloat>(
    center: &BigComplex<B>,
    radius: FloatExp,
    max_period: u32,
    cancelled: impl Fn() -> bool,
) -> Result<Option<Nucleus<B>>, Cancelled> {
    let Some(period) = ball_period(center, radius, max_period, &cancelled)? else {
        return Ok(None);
    };
    let bits = center.re.precision().max(center.im.precision());
    let tolerance = FloatExp::ONE.mul_pow2(-i32::try_from(bits).unwrap_or(i32::MAX) + 16);
    Ok(
        newton_nucleus(center, period, tolerance, &cancelled)?.map(|(c, newton_steps)| Nucleus {
            c,
            period,
            newton_steps,
        }),
    )
}

/// Size estimate of the minibrot whose nucleus has the periodic orbit `orbit` (Heiland-Allen
/// 2013): with `l = Π 2·z_q` and `b = 1 + Σ 1/l_q` over `q = 1 … P−1`, the size is
/// `1 / (b·l²)`. Its modulus is about the diameter of the minibrot's main cardioid (1 for the
/// whole set, 0.5 for the period-2 bulb), its argument the minibrot's rotation.
///
/// Returns `None` for an orbit that is not periodic.
#[must_use]
pub fn size_estimate(orbit: &crate::orbit::ReferenceOrbit) -> Option<FloatExpComplex> {
    let period = usize::try_from(orbit.period()?).ok()?;
    let one = FloatExpComplex::new(FloatExp::ONE, FloatExp::ZERO);
    let mut l = one;
    let mut b = one;
    for &z in &orbit.as_floatexp()[1..period] {
        l = (z * l).scale(FloatExp::from_f64(2.0));
        b = b + one / l;
    }
    Some(one / (b * l * l))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mellow_math::Big;

    fn point(re: &str, im: &str, bits: u32) -> BigComplex<Big> {
        BigComplex::parse(re, im, bits).unwrap()
    }

    fn f64_of(c: &BigComplex<Big>) -> (f64, f64) {
        c.to_floatexp().to_f64()
    }

    #[test]
    fn ball_finds_the_periods_of_known_components() {
        let r = FloatExp::from_f64(1e-3);
        let p = |re, im| ball_period(&point(re, im, 128), r, 1000, || false).unwrap();
        assert_eq!(p("0.0005", "0"), Some(1)); // the main cardioid's nucleus 0
        assert_eq!(p("0.01", "0"), None); // its ball never grows to reach 0
        assert_eq!(p("-1.0005", "0"), Some(2)); // near the period-2 nucleus −1
        assert_eq!(p("-0.1225", "0.7448"), Some(3)); // near the upper period-3 nucleus
        assert_eq!(p("2", "0"), None); // escapes
    }

    #[test]
    fn newton_converges_to_known_nuclei() {
        let tol = FloatExp::ONE.mul_pow2(-200);
        // Period 3: c³ + 2c² + c + 1 = 0 has the root −0.12256116687665… + 0.74486176661974…i.
        let (c, steps) = newton_nucleus(&point("-0.12", "0.74", 256), 3, tol, || false)
            .unwrap()
            .unwrap();
        let (re, im) = f64_of(&c);
        assert!((re + 0.122_561_166_876_654).abs() < 1e-14, "{re}");
        assert!((im - 0.744_861_766_619_744).abs() < 1e-14, "{im}");
        assert!(steps < 20, "{steps}");
        // Converged to full precision: z_3(c) is tiny.
        let mut z = BigComplex::<Big>::zero(256);
        for _ in 0..3 {
            z = z.sqr_add(&c);
        }
        assert!(z.to_floatexp().norm().log2() < -190.0);
        // An escaping start gives no nucleus.
        assert_eq!(
            newton_nucleus(&point("1", "1", 128), 20, tol, || false),
            Ok(None)
        );
        assert_eq!(
            newton_nucleus(&point("-0.12", "0.74", 128), 3000, tol, || true),
            Err(Cancelled)
        );
    }

    #[test]
    fn deep_minibrot_near_the_seahorse_point() {
        // At spacing ~4e-9 the view around P holds a minibrot (P2.1: 41% interior).
        let bits = 128;
        let center = point(
            "-0.743643887037158704752191506114774",
            "0.131825904205311970493132056385139",
            bits,
        );
        let radius = FloatExp::from_f64(4.2e-9 * 734.0);
        let n = find_nucleus(&center, radius, 100_000, || false)
            .unwrap()
            .expect("a nucleus near P");
        let d = n.c.sub(&center).to_floatexp().norm();
        assert!(d < radius, "nucleus {d} away, radius {radius}");
        assert!(n.period > 10, "period {}", n.period);
        // The nucleus orbit closes: z_P ≈ 0 to the precision used.
        let mut z = BigComplex::<Big>::zero(bits);
        for _ in 0..n.period {
            z = z.sqr_add(&n.c);
        }
        assert!(z.to_floatexp().norm().log2() < -100.0);
    }

    #[test]
    fn size_estimates_of_known_components() {
        use crate::orbit::{periodic_reference, reference};
        let size = |re, im, p| {
            let orbit = periodic_reference(&point(re, im, 128), p, || false).unwrap();
            size_estimate(&orbit).unwrap().to_f64()
        };
        assert_eq!(size("0", "0", 1), (1.0, 0.0));
        assert_eq!(size("-1", "0", 2), (0.5, 0.0));
        // The period-3 minibrot on the real axis: its cardioid spans −1.7685 … −1.75.
        let (re, im) = size("-1.754877666246692760049508896358528", "0", 3);
        assert!(
            (0.017..0.021).contains(&re.abs()) && im.abs() < 1e-12,
            "{re} {im}"
        );
        let plain = reference(&point("-1", "0", 128), 10, || false).unwrap();
        assert!(size_estimate(&plain).is_none());
    }

    #[test]
    fn cancelled_searches_stop() {
        let c = point("-0.75", "0.001", 128);
        assert_eq!(
            ball_period(&c, FloatExp::from_f64(1e-300), 100_000, || true),
            Err(Cancelled)
        );
        assert!(find_nucleus(&c, FloatExp::from_f64(1e-6), 100, || false).is_ok());
    }
}
