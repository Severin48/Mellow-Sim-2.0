//! Bilinear approximation (BLA, Zhuoran 2021): while a pixel's deviation `δz` stays small next
//! to the reference, `l` perturbation steps from reference index `m` collapse into one linear
//! map `δz_{m+l} ≈ A·δz_m + B·δc`. A binary table of such maps (lengths 2, 4, 8, …) lets each
//! pixel skip most iterations at depth.
//!
//! See `documentation/architecture.md` §3.4.

use mellow_math::{FloatExp, FloatExpComplex};

use crate::orbit::ReferenceOrbit;
use crate::perturb::Delta;

/// `log₂` of the pixel shift a BLA table is built to stay below, per binding step: see
/// [`bla_epsilon`].
///
/// Tuned against ground truth (P2.4): dropping `δz²` in a step where `|δz| = ε·|Z|` moves the
/// pixel by about `ε·d` pixels, `d` being its distance from the reference in pixels, and the
/// shifts add up over the steps where the radius binds. Worst `|Δμ|` over the test scenes
/// (always the 1e-30 seahorse scene, 65000 iterations): 2⁻²⁶ px 0.014 (fails the 0.01
/// criterion), 2⁻²⁸ px 0.0027, 2⁻³⁰ px 0.00063. A fixed `ε` instead had to be 2⁻³⁶ at 1280×720
/// to pass, and would need to shrink with the image size.
pub const BLA_PIXEL_SHIFT_LOG2: i32 = -30;

/// The BLA `ε` for a view with pixel spacing `spacing` whose pixels lie within `dc_max` of the
/// reference: `2^BLA_PIXEL_SHIFT_LOG2 · spacing / dc_max`, so the error, expressed as a shift of
/// the pixel, is the same at any image size and reference distance.
#[must_use]
pub fn bla_epsilon(spacing: FloatExp, dc_max: FloatExp) -> FloatExp {
    let d = dc_max.abs().max(spacing.abs());
    (spacing.abs() / d).mul_pow2(BLA_PIXEL_SHIFT_LOG2)
}

/// Shortest step the table stores, as `log₂` of its length. Single steps are not stored: one
/// plain perturbation step costs about as much as applying one, and leaving them out halves
/// the table.
pub const BLA_MIN_LEVEL: u32 = 1;

/// One table entry: `δz_{m+l} ≈ a·δz_m + b·δc`, valid while `|δz_m| < r` (tested as
/// `|re| + |im| < r`, see [`Delta::within`]).
#[derive(Debug, Clone, Copy)]
pub struct BlaStep<D: Delta> {
    /// Coefficient of `δz`.
    pub a: D,
    /// Coefficient of `δc`.
    pub b: D,
    /// Validity radius in the delta type's own representation.
    pub r: D::Radius,
}

/// A step during the build: all in [`FloatExp`], so nothing over- or underflows.
#[derive(Debug, Clone, Copy)]
struct Entry {
    a: FloatExpComplex,
    b: FloatExpComplex,
    r: FloatExp,
}

impl Entry {
    /// The single step from reference index `m` (`Z = Z_m`): `A = 2·Z`, `B = 1`, `r = ε·|Z|`.
    fn single(z: FloatExpComplex, eps: FloatExp) -> Self {
        Self {
            a: FloatExpComplex::new(z.re.mul_pow2(1), z.im.mul_pow2(1)),
            b: FloatExpComplex::new(FloatExp::ONE, FloatExp::ZERO),
            r: z.norm() * eps,
        }
    }

    /// `self` followed by `next`: `A = A_y·A_x`, `B = A_y·B_x + B_y`, and
    /// `r = min(r_x, max(0, (r_y − |B_x|·|δc|max) / |A_x|))`.
    fn then(self, next: Self, dc_max: FloatExp) -> Self {
        let r_next = (next.r - self.b.norm() * dc_max) / self.a.norm();
        Self {
            a: next.a * self.a,
            b: next.a * self.b + next.b,
            r: self.r.min(r_next.max(FloatExp::ZERO)),
        }
    }
}

/// The BLA table of one reference orbit for pixels with `|δc| ≤ dc_max`.
///
/// Level `k` holds the steps of length `2^(k + BLA_MIN_LEVEL)` that start at the reference
/// indices `m = 1 + j·2^(k + BLA_MIN_LEVEL)` and end at most at the last stored iterate (steps
/// never start at `Z_0 = 0`, where the linear part vanishes). That is about one entry per
/// iterate in total.
#[derive(Debug, Clone)]
pub struct BlaTable<D: Delta> {
    levels: Vec<Vec<BlaStep<D>>>,
    dc_max: FloatExp,
}

impl<D: Delta> BlaTable<D> {
    /// Builds the table for `orbit` and the pixels of a view with spacing `spacing` that lie
    /// within `dc_max` of the reference, with `ε` from [`bla_epsilon`].
    #[must_use]
    pub fn new(orbit: &ReferenceOrbit, dc_max: FloatExp, spacing: FloatExp) -> Self {
        Self::with_epsilon(orbit, dc_max, bla_epsilon(spacing, dc_max))
    }

    /// Builds the table with an explicit `ε`: single steps are valid while `|δz| < ε·|Z|`.
    #[must_use]
    pub fn with_epsilon(orbit: &ReferenceOrbit, dc_max: FloatExp, eps: FloatExp) -> Self {
        let z = orbit.as_floatexp();
        let last = z.len() - 1;
        let dc_max = dc_max.abs();
        // Level BLA_MIN_LEVEL (length 2) from pairs of single steps at m = 1, 3, 5, …
        let mut level: Vec<Entry> = (1..last)
            .step_by(2)
            .take_while(|&m| m + 2 <= last)
            .map(|m| Entry::single(z[m], eps).then(Entry::single(z[m + 1], eps), dc_max))
            .collect();
        let mut levels = Vec::new();
        while !level.is_empty() {
            levels.push(level.iter().map(|e| D::bla_step(e.a, e.b, e.r)).collect());
            level = level
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[x, y]| x.then(*y, dc_max))
                .collect();
        }
        Self { levels, dc_max }
    }

    /// The `|δc|` bound the table was built for. Pixels farther from the reference must not
    /// use it; a much smaller bound would allow longer steps.
    #[must_use]
    pub fn dc_max(&self) -> FloatExp {
        self.dc_max
    }

    /// Number of levels (the longest step is `2^(levels + BLA_MIN_LEVEL − 1)`).
    #[must_use]
    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// Total number of entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.levels.iter().map(Vec::len).sum()
    }

    /// `true` if the table has no entries (orbits shorter than 3 iterates).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    /// The longest valid step from reference index `m` for the deviation `dz`, at most
    /// `max_len` iterations long: the entry and its length.
    ///
    /// A merged radius is at most the radius of its first half, which is the entry one level
    /// down at the same `m`. So radii shrink with the level, and the search climbs from the
    /// shortest step: a failing first test (the common case where BLA does not apply) costs
    /// one comparison.
    #[inline]
    #[must_use]
    pub fn lookup(&self, m: usize, dz: D, max_len: u32) -> Option<(&BlaStep<D>, u32)> {
        let i = m.wrapping_sub(1);
        if m == 0 || i.trailing_zeros() < BLA_MIN_LEVEL {
            return None;
        }
        let aligned = (i.trailing_zeros() - BLA_MIN_LEVEL) as usize;
        let mut best = None;
        for (k, level) in self.levels.iter().enumerate().take(aligned + 1) {
            let shift = k as u32 + BLA_MIN_LEVEL;
            let len = 1u32 << shift;
            match level.get(i >> shift) {
                Some(step) if len <= max_len && dz.within(step.r) => best = Some((step, len)),
                _ => break,
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orbit::reference;
    use mellow_math::{Big, BigComplex, F64Complex};

    fn orbit(re: &str, im: &str, max_iter: u32) -> ReferenceOrbit {
        reference(
            &BigComplex::<Big>::parse(re, im, 256).unwrap(),
            max_iter,
            || false,
        )
        .unwrap()
    }

    #[test]
    fn table_layout() {
        // 1001 iterates: steps start at m = 1 and end at m + l ≤ 1000.
        let o = orbit("0", "1", 1000);
        let t =
            BlaTable::<F64Complex>::new(&o, FloatExp::from_f64(1e-20), FloatExp::from_f64(1e-22));
        assert_eq!(t.levels[0].len(), 499); // m = 1, 3, …, 997 (length 2)
        assert_eq!(t.levels[1].len(), 249); // m = 1, 5, …, 993 (length 4)
        assert_eq!(t.levels(), 9); // longest: 512 from m = 1
        assert_eq!(t.levels[8].len(), 1);
        assert!(t.len() < o.len());
        assert!(!t.is_empty());
        // Short orbits give an empty table.
        let short = orbit("0", "1", 2);
        assert!(BlaTable::<F64Complex>::new(&short, FloatExp::ONE, FloatExp::ONE).is_empty());
    }

    /// A merged step equals the composition of its single steps (exactly, for `δz = 0`), and
    /// approximates plain perturbation for small `δz`.
    #[test]
    fn steps_match_plain_perturbation() {
        let o = orbit("-0.5", "0.3", 64); // main cardioid: bounded
        let dc = F64Complex::new(1e-15, -2e-15);
        let t =
            BlaTable::<F64Complex>::new(&o, FloatExp::from_f64(3e-15), FloatExp::from_f64(1e-16));
        let z = o.as_f64();
        // From m = 1 with δz_1 = δc (the plain loop's first step), compare after 2^k steps.
        for (k, level) in t.levels.iter().enumerate() {
            let len = 1usize << (k as u32 + BLA_MIN_LEVEL);
            let step = &level[0];
            let bla = step.a * dc + step.b * dc;
            let mut dz = dc;
            for &zm in &z[1..=len] {
                dz = dz.step(zm, dc);
            }
            let err = (bla - dz).norm_sqr().sqrt() / dz.norm_sqr().sqrt();
            assert!(err < 1e-9, "level {k}: {bla:?} vs {dz:?} ({err:e})");
        }
    }

    #[test]
    fn lookup_takes_the_longest_valid_aligned_step() {
        let o = orbit("-0.5", "0.3", 1000);
        let t =
            BlaTable::<F64Complex>::new(&o, FloatExp::from_f64(1e-30), FloatExp::from_f64(1e-32));
        let tiny = F64Complex::new(1e-30, 0.0);
        // m = 1: aligned with every level; the longest valid step is long.
        let (_, len) = t.lookup(1, tiny, u32::MAX).unwrap();
        assert!(len >= 64, "{len}");
        // max_len caps it.
        assert_eq!(t.lookup(1, tiny, 5).unwrap().1, 4);
        assert!(t.lookup(1, tiny, 1).is_none());
        // m = 5 (i = 4): at most length 4; m = 2 (i = 1): no stored step; m = 0: never.
        assert_eq!(t.lookup(5, tiny, u32::MAX).unwrap().1, 4);
        assert!(t.lookup(2, tiny, u32::MAX).is_none());
        assert!(t.lookup(0, tiny, u32::MAX).is_none());
        // A large δz invalidates every step.
        assert!(t.lookup(1, F64Complex::new(0.5, 0.0), u32::MAX).is_none());
    }

    #[test]
    fn epsilon_scales_with_the_reference_distance_in_pixels() {
        let s = FloatExp::from_f64(1e-300);
        let e = |px: f64| bla_epsilon(s, s * FloatExp::from_f64(px)).log2();
        assert!((e(1.0) - f64::from(BLA_PIXEL_SHIFT_LOG2)).abs() < 1e-12);
        assert!((e(1024.0) - f64::from(BLA_PIXEL_SHIFT_LOG2 - 10)).abs() < 1e-12);
        // A bound below one pixel counts as one pixel.
        assert_eq!(e(0.0), e(1.0));
    }

    #[test]
    fn radii_shrink_with_the_level() {
        let o = orbit("0", "1", 4000);
        let t = BlaTable::<FloatExpComplex>::new(
            &o,
            FloatExp::from_f64(1e-40),
            FloatExp::from_f64(1e-43),
        );
        for k in 1..t.levels() {
            for (j, step) in t.levels[k].iter().enumerate() {
                assert!(step.r <= t.levels[k - 1][2 * j].r, "level {k}, entry {j}");
            }
        }
    }

    #[test]
    fn radius_shrinks_with_dc_max() {
        let o = orbit("-0.5", "0.3", 256);
        let eps = FloatExp::ONE.mul_pow2(-40);
        let small = BlaTable::<FloatExpComplex>::with_epsilon(&o, FloatExp::from_f64(1e-30), eps);
        let large = BlaTable::<FloatExpComplex>::with_epsilon(&o, FloatExp::from_f64(1e-10), eps);
        let r = |t: &BlaTable<FloatExpComplex>| t.levels.last().unwrap()[0].r;
        assert!(r(&small) > r(&large));
        assert_eq!(small.dc_max(), FloatExp::from_f64(1e-30));
    }
}
