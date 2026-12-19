//! Perturbation with rebasing: each pixel iterates only its deviation `δz` from a reference
//! orbit, in low precision, and jumps back to the start of the reference when its own orbit
//! comes closer to 0 than to the reference (Zhuoran 2021). One reference serves the whole
//! image; no glitch detection is needed.
//!
//! See `documentation/architecture.md` §3.2–3.3.

use std::fmt::Debug;

use mellow_math::{F64Complex, FloatExp, FloatExpComplex};

use crate::bla::{BlaStep, BlaTable};
use crate::escape::{ESCAPE_RADIUS_SQ, Escape, smooth_mu};
use crate::orbit::ReferenceOrbit;

/// Interior check: two pixel states `(m, δz)` count as a repeat when `m` is the same reference
/// index and the deviations differ by at most `2^this · |δz|` (max-norm). With the same `m`,
/// `z_n − z_saved = δz_n − δz_saved` exactly. Being relative to `δz`, the test follows the
/// scale of the pixel's own dynamics: near a minibrot at depth 1e-598, orbits of escaping
/// pixels repeat to 1e-500 relative to `|z|` for many periods (an earlier test relative to
/// `|z|` proved them all interior), but not relative to their `δz`.
///
/// It is loose on purpose: a rebase with cancellation (`δz := Z_m + δz`, `|z| ≪ |δz|`) leaves
/// an error of `2⁻⁵³·|δz_old|` in the new `δz`, so converged cycles can stall at 2⁻¹⁸ relative
/// (traced in a period-133 minibrot). The proof rests on the contraction test
/// ([`CYCLE_MAX_DERIVATIVE_SQ`]): a state that returns close to itself under a strongly
/// contracting map lies near an attracting cycle.
pub const CYCLE_REL_LOG2: i32 = -10;

/// Interior check: a repeat only counts if the orbit contracted strongly between the two
/// states, `|∂z_n/∂z_saved|² < this` (`|d| < 2⁻¹⁰`). Slowly escaping orbits near parabolic
/// points and orbits shadowing a deep minibrot repeat closely too, but with a derivative near
/// 1 or growing. Measured (P2.4, interior proven / interior, with [`CYCLE_REL_LOG2`] = −10):
/// seahorse 1e-6 33.6/41.2%, period-39 minibrot 7.6/9.6%, period-133 minibrot (1e-99) at
/// 5000 iterations 2.8/10.2%; `|d|² < 2⁻⁴⁰` proved 28.1%, 6.3% and 1.0%. All match ground truth.
/// Minibrot interiors converge by the multiplier once per *period*, so deep ones need many
/// iterations to prove.
pub const CYCLE_MAX_DERIVATIVE_SQ: f64 = 1.0 / (1u64 << 20) as f64;

/// First Brent cycle-check interval of the perturbation loop. It doubles each time it runs
/// out.
const FIRST_CYCLE_CHECK_LEN: u32 = 8;

/// A complex number type for perturbation deltas: [`F64Complex`] while the pixel spacing is in
/// the `f64` range, [`FloatExpComplex`] below it. [`Perturbation`] is generic over it, so each
/// type gets its own monomorphized loop.
pub trait Delta: Copy + Debug + Send + Sync + 'static {
    /// Short name for logs and test messages.
    const NAME: &'static str;

    /// A BLA validity radius in the representation [`Delta::within`] compares against.
    type Radius: Copy + Debug + Send + Sync;

    /// The reference iterates in this type.
    fn reference(orbit: &ReferenceOrbit) -> &[Self];

    /// Converts a pixel offset `δc` (rounding to `f64` saturates, see
    /// [`mellow_math::FloatExp::to_f64`]).
    fn from_floatexp(d: FloatExpComplex) -> Self;

    /// Converts a BLA step built in [`FloatExp`]. A step whose coefficients leave the type's
    /// range gets radius 0, so it is never used.
    fn bla_step(a: FloatExpComplex, b: FloatExpComplex, r: FloatExp) -> BlaStep<Self>;

    /// The value 0.
    fn zero() -> Self;

    /// One perturbation step `(2·Z + δz)·δz + δc`, which equals `2·Z·δz + δz² + δc`.
    #[must_use]
    fn step(self, z_ref: Self, dc: Self) -> Self;

    /// `self + rhs`.
    #[must_use]
    fn add(self, rhs: Self) -> Self;

    /// `self · rhs`.
    #[must_use]
    fn mul(self, rhs: Self) -> Self;

    /// `|self|²` as `f64` (for the escape test and `μ`; saturates like `to_f64`).
    fn norm_sqr_f64(self) -> f64;

    /// `|self|²` without over- or underflow (for the derivative where `f64` saturates).
    fn norm_sqr_floatexp(self) -> FloatExp;

    /// `|self| < |other|`, exactly in the type's own range.
    fn smaller_than(self, other: Self) -> bool;

    /// `|re| + |im| < r`, which implies `|self| < r` (no squares, so no underflow).
    fn within(self, r: Self::Radius) -> bool;

    /// `|self − other| ≤ 2^rel_log2 · |self|`, both in the max-norm.
    fn close_to(self, other: Self, rel_log2: i32) -> bool;
}

impl Delta for F64Complex {
    const NAME: &'static str = "f64";
    type Radius = f64;

    fn reference(orbit: &ReferenceOrbit) -> &[Self] {
        orbit.as_f64()
    }

    fn from_floatexp(d: FloatExpComplex) -> Self {
        Self::from(d)
    }

    fn bla_step(a: FloatExpComplex, b: FloatExpComplex, r: FloatExp) -> BlaStep<Self> {
        let (a, b) = (Self::from(a), Self::from(b));
        // Coefficients near the f64 limit would overflow when multiplied by δz or δc.
        let fits = |z: Self| z.norm_l1() < 1e300;
        let r = if fits(a) && fits(b) { r.to_f64() } else { 0.0 };
        BlaStep { a, b, r }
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
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }

    #[inline]
    fn norm_sqr_f64(self) -> f64 {
        self.norm_sqr()
    }

    fn norm_sqr_floatexp(self) -> FloatExp {
        FloatExpComplex::from_f64(self.re, self.im).norm_sqr()
    }

    #[inline]
    fn smaller_than(self, other: Self) -> bool {
        self.norm_sqr() < other.norm_sqr()
    }

    #[inline]
    fn within(self, r: f64) -> bool {
        self.norm_l1() < r
    }

    #[inline]
    fn close_to(self, other: Self, rel_log2: i32) -> bool {
        let tol = self.re.abs().max(self.im.abs()) * 2f64.powi(rel_log2);
        let d = self - other;
        (d.re.abs() <= tol) & (d.im.abs() <= tol)
    }
}

impl Delta for FloatExpComplex {
    const NAME: &'static str = "floatexp";
    type Radius = FloatExp;

    fn reference(orbit: &ReferenceOrbit) -> &[Self] {
        orbit.as_floatexp()
    }

    fn from_floatexp(d: FloatExpComplex) -> Self {
        d
    }

    fn bla_step(a: FloatExpComplex, b: FloatExpComplex, r: FloatExp) -> BlaStep<Self> {
        BlaStep { a, b, r }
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
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }

    #[inline]
    fn norm_sqr_f64(self) -> f64 {
        self.norm_sqr().to_f64()
    }

    fn norm_sqr_floatexp(self) -> FloatExp {
        self.norm_sqr()
    }

    #[inline]
    fn smaller_than(self, other: Self) -> bool {
        self.norm_sqr() < other.norm_sqr()
    }

    #[inline]
    fn within(self, r: FloatExp) -> bool {
        self.norm_l1() < r
    }

    #[inline]
    fn close_to(self, other: Self, rel_log2: i32) -> bool {
        let tol = self.re.abs().max(self.im.abs()).mul_pow2(rel_log2);
        let d = self - other;
        d.re.abs() <= tol && d.im.abs() <= tol
    }
}

/// Everything a pixel needs besides its `δc`: the reference iterates, an optional BLA table
/// built from the same orbit, and whether to run interior checks.
#[derive(Debug, Clone, Copy)]
pub struct Perturbation<'a, D: Delta> {
    /// The reference iterates in the delta type ([`Delta::reference`]), at least `Z_0` and
    /// `Z_1`. A periodic orbit ends with `Z_P = 0`.
    pub reference: &'a [D],
    /// BLA table of the same orbit, built for a `|δc|` bound that covers every pixel.
    pub bla: Option<&'a BlaTable<D>>,
    /// Brent cycle detection with a contraction test ([`CYCLE_REL_LOG2`],
    /// [`CYCLE_MAX_DERIVATIVE_SQ`]); proven interior pixels report [`Escape::Periodic`].
    /// Costs one multiplication per step besides the occasional comparison.
    pub interior: bool,
}

impl<'a, D: Delta> Perturbation<'a, D> {
    /// Plain perturbation (no BLA, no interior checks) around `reference`.
    #[must_use]
    pub fn plain(reference: &'a [D]) -> Self {
        Self {
            reference,
            bla: None,
            interior: false,
        }
    }

    /// Iterates the pixel `c = C + δc` around the reference orbit (of `C`) for at most
    /// `max_iter` steps and reports the escape like [`crate::escape_time`]: same iteration
    /// numbering, bail-out radius and `μ`.
    ///
    /// Each step is either the longest valid BLA step from the current reference index `m`
    /// (§3.4) or one plain perturbation step. Then rebasing (§3.3): if `|Z_m + δz| < |δz|`, or
    /// `Z_m` is the last stored iterate, the pixel continues from the start of the reference
    /// with `δz := Z_m + δz`. The global iteration count `n` keeps running; only `m` restarts.
    /// For a periodic orbit (`Z_P = 0`) the restart at the end changes nothing but `m`.
    ///
    /// With `interior`, the loop also keeps `|∂z_n/∂z|` since the last Brent save point, and
    /// reports [`Escape::Periodic`] when the state `(m, δz)` after a step (and rebase) repeats
    /// the saved one ([`CYCLE_REL_LOG2`]) while that derivative shows contraction. The joint
    /// state of an interior pixel and its reference recurs when the reference is periodic, or
    /// when rebasing restarts it at the same phase of the pixel's cycle; a bounded plain
    /// reference that the pixel shadows without rebasing gives no proof (only lost time). `|z|²` saturates to 0 or ∞ in `f64`, which
    /// only makes the contraction test stricter (∞, or NaN from ∞·0, fails it) or reflects a
    /// truly tiny `|z|` (0).
    ///
    /// # Panics
    /// If `reference` holds fewer than 2 iterates ([`crate::orbit::reference`] always stores 2).
    #[must_use]
    pub fn pixel(&self, dc: D, max_iter: u32) -> Escape {
        let mut state = State::new();
        self.run(&mut state, dc, max_iter, |_| false)
            .expect("a run that never leaves finishes")
    }

    /// Runs steps from `state` until the pixel escapes, is proven interior or reaches
    /// `max_iter` (`Some`), or until `leave(δz)` holds after a step (`None`, with `state`
    /// updated). At least one step runs, so alternating runs always make progress.
    #[inline]
    fn run(
        &self,
        state: &mut State<D>,
        dc: D,
        max_iter: u32,
        leave: impl Fn(D) -> bool,
    ) -> Option<Escape> {
        let reference = self.reference;
        assert!(reference.len() >= 2, "a reference orbit has Z_0 and Z_1");
        let last = reference.len() - 1;
        // Locals for the hot loop; written back only when leaving.
        let State {
            mut dz,
            mut m,
            mut n,
            mut z,
            mut abs_z_sq,
            mut saved,
            mut saved_m,
            mut deriv,
            mut check_len,
            mut next_save,
        } = *state;
        while n < max_iter {
            let bla = self.bla.and_then(|t| t.lookup(m, dz, max_iter - n));
            if let Some((step, len)) = bla {
                dz = step.a.mul(dz).add(step.b.mul(dc));
                if self.interior {
                    deriv.mul(step.a.norm_sqr_f64(), || step.a.norm_sqr_floatexp());
                }
                m += len as usize;
                n += len;
            } else {
                if self.interior {
                    deriv.mul(4.0 * abs_z_sq, || z.norm_sqr_floatexp().mul_pow2(2));
                }
                dz = dz.step(reference[m], dc);
                m += 1;
                n += 1;
            }
            z = reference[m].add(dz);
            abs_z_sq = z.norm_sqr_f64();
            if abs_z_sq > ESCAPE_RADIUS_SQ {
                return Some(Escape::Escaped {
                    iter: n,
                    mu: smooth_mu(n, abs_z_sq),
                });
            }
            if m == last || z.smaller_than(dz) {
                dz = z;
                m = 0;
            }
            if self.interior {
                if m == saved_m
                    && deriv.below(CYCLE_MAX_DERIVATIVE_SQ)
                    && dz.close_to(saved, CYCLE_REL_LOG2)
                {
                    return Some(Escape::Periodic { iter: n });
                }
                if n >= next_save {
                    saved = dz;
                    saved_m = m;
                    deriv = Derivative::ONE;
                    check_len = check_len.saturating_mul(2);
                    next_save = n.saturating_add(check_len);
                }
            }
            if leave(dz) {
                *state = State {
                    dz,
                    m,
                    n,
                    z,
                    abs_z_sq,
                    saved,
                    saved_m,
                    deriv,
                    check_len,
                    next_save,
                };
                return None;
            }
        }
        Some(Escape::Interior)
    }
}

/// `f64` factors of the derivative product stay in `[DERIV_TINY, 1/DERIV_TINY]`; others go
/// through [`FloatExp`].
const DERIV_TINY: f64 = 1.0 / (1u128 << 100) as f64 / (1u128 << 100) as f64;

/// `|∂z_n/∂z_saved|²` over many steps: a plain `f64` product for the common case, folded into a
/// [`FloatExp`] scale when it leaves `[DERIV_TINY, 1/DERIV_TINY]`. Near a deep minibrot the
/// factors span 10^±1000 (long BLA steps, near-zero returns), which a bare `f64` turns into
/// `∞·0 = NaN`.
#[derive(Debug, Clone, Copy)]
struct Derivative {
    acc: f64,
    scale: FloatExp,
}

impl Derivative {
    const ONE: Self = Self {
        acc: 1.0,
        scale: FloatExp::ONE,
    };

    /// Multiplies by `factor`, or by the exact `wide()` when `factor` lies outside
    /// `[DERIV_TINY, 1/DERIV_TINY]` (it under- or overflowed, or is NaN).
    #[inline]
    fn mul(&mut self, factor: f64, wide: impl FnOnce() -> FloatExp) {
        if (DERIV_TINY..=1.0 / DERIV_TINY).contains(&factor) {
            self.acc *= factor;
            if !(DERIV_TINY..=1.0 / DERIV_TINY).contains(&self.acc) {
                self.scale = self.scale * FloatExp::from_f64(self.acc);
                self.acc = 1.0;
            }
        } else {
            self.scale = self.scale * wide();
        }
    }

    /// `self < bound`.
    fn below(self, bound: f64) -> bool {
        self.scale * FloatExp::from_f64(self.acc) < FloatExp::from_f64(bound)
    }
}

/// The loop state of one pixel, carried across a change of delta type.
#[derive(Debug, Clone, Copy)]
struct State<D> {
    dz: D,
    m: usize,
    n: u32,
    /// The current iterate `z = Z_m + δz` and `|z|²` (for the derivative of the next step).
    z: D,
    abs_z_sq: f64,
    /// Interior check: Brent save point `(m, δz)`, and `|∂z_n/∂z|²` since then. Only the
    /// modulus matters, and `|2·z|² = 4·|z|²` reuses the escape test's `|z|²`.
    saved: D,
    saved_m: usize,
    deriv: Derivative,
    check_len: u32,
    next_save: u32,
}

impl<D: Delta> State<D> {
    fn new() -> Self {
        Self {
            dz: D::zero(),
            m: 0,
            n: 0,
            z: D::zero(),
            abs_z_sq: 0.0,
            saved: D::zero(),
            saved_m: usize::MAX,
            deriv: Derivative::ONE,
            check_len: FIRST_CYCLE_CHECK_LEN,
            next_save: FIRST_CYCLE_CHECK_LEN,
        }
    }

    fn convert<E>(self, f: impl Fn(D) -> E) -> State<E> {
        State {
            dz: f(self.dz),
            m: self.m,
            n: self.n,
            z: f(self.z),
            abs_z_sq: self.abs_z_sq,
            saved: f(self.saved),
            saved_m: self.saved_m,
            deriv: self.deriv,
            check_len: self.check_len,
            next_save: self.next_save,
        }
    }
}

/// [`MixedPerturbation`] runs `f64` steps while `|δz| > 2^this` (and `δc` is negligible): then
/// `δz²` (≥ 2⁻¹⁰⁰⁰) stays normal, and reference iterates that flush to 0 in `f64` (below
/// 1e-308) are negligible next to `δz`.
pub const F64_STEPS_MIN_LOG2: i32 = -500;

/// [`MixedPerturbation`] runs `f64` steps only while `|δc| < 2^-this · |δz|`, so dropping `δc`
/// (it underflows in `f64` at depth) changes `δz` by less than its rounding.
pub const F64_STEPS_DC_MARGIN_LOG2: i32 = 60;

/// Perturbation with [`FloatExpComplex`] deltas that switches a pixel to `f64` steps while its
/// `|δz|` is far inside the `f64` range and `|δc|` is negligible next to it, and back when
/// `|δz|` drops (after a rebase near a tiny reference iterate). Deep pixels spend their
/// early, tiny-`δz` iterations in BLA steps and most of the rest in `f64`, about 15× cheaper
/// per step than `FloatExp`.
///
/// Both halves must come from the same reference orbit (and BLA tables built for the same
/// pixels).
#[derive(Debug, Clone, Copy)]
pub struct MixedPerturbation<'a> {
    /// The `FloatExp` loop (tiny `|δz|`).
    pub floatexp: Perturbation<'a, FloatExpComplex>,
    /// The `f64` loop (the rest).
    pub f64: Perturbation<'a, F64Complex>,
}

impl MixedPerturbation<'_> {
    /// Iterates the pixel `C + dc` like [`Perturbation::pixel`] (same steps and checks, only
    /// the number type changes).
    #[must_use]
    pub fn pixel(&self, dc: FloatExpComplex, max_iter: u32) -> Escape {
        let floor = FloatExp::ONE
            .mul_pow2(F64_STEPS_MIN_LOG2)
            .max(dc.norm_l1().mul_pow2(F64_STEPS_DC_MARGIN_LOG2));
        // Saturates to ∞ for large δc: then the f64 loop is never entered.
        let floor_f64 = floor.to_f64();
        let dc_f64 = F64Complex::from(dc);
        let mut state = State::new();
        loop {
            if let Some(e) = self
                .floatexp
                .run(&mut state, dc, max_iter, |dz| dz.norm_l1() > floor)
            {
                return e;
            }
            let mut fast = state.convert(F64Complex::from);
            if let Some(e) = self
                .f64
                .run(&mut fast, dc_f64, max_iter, |dz| dz.norm_l1() <= floor_f64)
            {
                return e;
            }
            state = fast.convert(|z| FloatExpComplex::from_f64(z.re, z.im));
        }
    }
}

/// Plain perturbation of the pixel `C + dc` around `reference` (see [`Perturbation::pixel`]):
/// no BLA, no interior checks, so it never reports [`Escape::Periodic`].
///
/// # Panics
/// If `reference` holds fewer than 2 iterates.
#[must_use]
pub fn perturb<D: Delta>(reference: &[D], dc: D, max_iter: u32) -> Escape {
    Perturbation::plain(reference).pixel(dc, max_iter)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::escape_time;
    use crate::ground_truth::{TruthSample, compare, default_sample_pixels, truth_samples};
    use crate::orbit::{periodic_reference, reference};
    use mellow_math::{Big, BigComplex, FloatExp};

    /// How to render the samples in [`samples`].
    #[derive(Clone, Copy)]
    struct Mode {
        bla: bool,
        interior: bool,
    }

    const PLAIN: Mode = Mode {
        bla: false,
        interior: false,
    };
    const FULL: Mode = Mode {
        bla: true,
        interior: true,
    };

    /// Pixel offset `δc` of pixel `(x, y)` from the center of a `w × h` view with spacing `s`.
    fn pixel_dc((x, y): (u32, u32), (w, h): (u32, u32), s: FloatExp) -> FloatExpComplex {
        let dx = FloatExp::from_f64(f64::from(x) + 0.5 - 0.5 * f64::from(w)) * s;
        let dy = FloatExp::from_f64(0.5 * f64::from(h) - (f64::from(y) + 0.5)) * s;
        FloatExpComplex::new(dx, dy)
    }

    /// Renders the default samples of a `w × h` view around `center` with spacing `s` by
    /// perturbation in `D` around `orbit` (of the point `center + offset`), and by ground truth.
    fn samples<D: Delta>(
        center: &BigComplex<Big>,
        s: FloatExp,
        (w, h): (u32, u32),
        max_iter: u32,
        (orbit, offset): (&ReferenceOrbit, FloatExpComplex),
        mode: Mode,
    ) -> (Vec<TruthSample>, Vec<Escape>) {
        let pixels = default_sample_pixels(w, h);
        let truth = truth_samples(center, s, (w, h), &pixels, max_iter);
        let half_diag = s * FloatExp::from_f64(f64::from(w).hypot(f64::from(h)) * 0.5);
        let table = BlaTable::<D>::new(orbit, offset.norm() + half_diag, s);
        let p = Perturbation {
            reference: D::reference(orbit),
            bla: mode.bla.then_some(&table),
            interior: mode.interior,
        };
        let fast = pixels
            .iter()
            .map(|&px| p.pixel(D::from_floatexp(pixel_dc(px, (w, h), s) - offset), max_iter))
            .collect();
        (truth, fast)
    }

    fn parse(re: &str, im: &str, s: &str) -> (BigComplex<Big>, FloatExp) {
        let s: FloatExp = s.parse().unwrap();
        let bits = mellow_math::precision_for_spacing(s);
        (BigComplex::parse(re, im, bits).unwrap(), s)
    }

    fn check<D: Delta>(re: &str, im: &str, s: &str, max_iter: u32, mode: Mode) -> Vec<Escape> {
        let (center, s) = parse(re, im, s);
        let orbit = reference(&center, max_iter, || false).unwrap();
        let (truth, fast) = samples::<D>(
            &center,
            s,
            (64, 36),
            max_iter,
            (&orbit, FloatExpComplex::ZERO),
            mode,
        );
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
        fast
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

    const P: (&str, &str) = (
        "-0.743643887037158704752191506114774",
        "0.131825904205311970493132056385139",
    );

    #[test]
    fn f64_deltas_match_ground_truth() {
        // Seahorse valley at spacing 1e-20, and the c = i Misiurewicz point at 1e-50.
        for mode in [PLAIN, FULL] {
            check::<F64Complex>(P.0, P.1, "1e-20", 20_000, mode);
            check::<F64Complex>("0", "1", "1e-50", 5000, mode);
        }
    }

    #[test]
    fn floatexp_deltas_match_ground_truth() {
        for mode in [PLAIN, FULL] {
            check::<FloatExpComplex>("0", "1", "1e-50", 5000, mode);
            check::<FloatExpComplex>("0", "1", "1e-400", 5000, mode);
        }
    }

    #[test]
    fn interior_checks_prove_minibrot_pixels() {
        // The P zoom 1e6 baseline view at 64×36: a minibrot fills about 40% of it.
        for mode in [PLAIN, FULL] {
            let fast = check::<F64Complex>(P.0, P.1, "8.3e-8", 10_000, mode);
            let proven = fast
                .iter()
                .filter(|e| matches!(e, Escape::Periodic { .. }))
                .count();
            if mode.interior {
                assert!(proven * 5 > fast.len(), "{proven} of {}", fast.len());
            } else {
                assert_eq!(proven, 0);
            }
        }
    }

    #[test]
    fn periodic_reference_matches_ground_truth() {
        // The period-2 nucleus c = −1 as the reference for a view near the period-4 bulb
        // (offset 0.31 from it), and for a view around itself.
        let nucleus = BigComplex::<Big>::parse("-1", "0", 128).unwrap();
        let orbit = periodic_reference(&nucleus, 2, || false).unwrap();
        for (re, offset) in [("-1.31", -0.31), ("-1", 0.0)] {
            let (center, s) = parse(re, "0.0123", "1e-3");
            let offset = FloatExpComplex::from_f64(-offset, -0.0123);
            for mode in [PLAIN, FULL] {
                let (truth, fast) =
                    samples::<F64Complex>(&center, s, (64, 36), 5000, (&orbit, offset), mode);
                let report = compare(&truth, &fast);
                assert!(report.passes(), "{re}: {report:?}");
            }
        }
    }

    #[test]
    fn mixed_steps_match_floatexp_and_ground_truth() {
        let (w, h) = (64, 36);
        for (re, im, spacing, max_iter) in [("0", "1", "1e-400", 5000), ("0", "1", "1e-20", 3000)] {
            let (center, s) = parse(re, im, spacing);
            let orbit = reference(&center, max_iter, || false).unwrap();
            let dc_max = s * FloatExp::from_f64(40.0);
            let fe_table = BlaTable::<FloatExpComplex>::new(&orbit, dc_max, s);
            let f64_table = BlaTable::<F64Complex>::new(&orbit, dc_max, s);
            let floatexp = Perturbation {
                reference: orbit.as_floatexp(),
                bla: Some(&fe_table),
                interior: true,
            };
            let mixed = MixedPerturbation {
                floatexp,
                f64: Perturbation {
                    reference: orbit.as_f64(),
                    bla: Some(&f64_table),
                    interior: true,
                },
            };
            let pixels = default_sample_pixels(w, h);
            let truth = truth_samples(&center, s, (w, h), &pixels, max_iter);
            let fast: Vec<Escape> = pixels
                .iter()
                .map(|&px| mixed.pixel(pixel_dc(px, (w, h), s), max_iter))
                .collect();
            let report = compare(&truth, &fast);
            assert!(report.passes(), "{spacing}: {report:?}");
            for (&px, e) in pixels.iter().zip(&fast) {
                let pure = floatexp.pixel(pixel_dc(px, (w, h), s), max_iter);
                match (pure, *e) {
                    (Escape::Escaped { iter: i, mu: a }, Escape::Escaped { iter: j, mu: b }) => {
                        assert!(i.abs_diff(j) <= 1 && (a - b).abs() < 1e-6, "{pure:?} {e:?}");
                    }
                    _ => assert_eq!(pure, *e),
                }
            }
        }
    }

    #[test]
    fn f64_deltas_fail_below_their_range() {
        // At spacing 1e-330 the pixel offsets underflow to 0 in f64: every pixel becomes the
        // reference point and the image is flat. FloatExp still resolves it.
        let (center, s) = parse("0", "1", "1e-330");
        let orbit = reference(&center, 3000, || false).unwrap();
        let (_, fast) = samples::<F64Complex>(
            &center,
            s,
            (16, 9),
            3000,
            (&orbit, FloatExpComplex::ZERO),
            PLAIN,
        );
        assert!(fast.iter().all(|e| *e == fast[0]));
    }

    #[test]
    #[should_panic(expected = "Z_0 and Z_1")]
    fn short_reference_panics() {
        let _ = perturb(&[F64Complex::ZERO], F64Complex::ZERO, 10);
    }
}
