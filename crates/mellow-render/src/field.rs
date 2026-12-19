//! The per-pixel result of the iteration stage, before coloring, and the CPU renderer that
//! produces it.
//!
//! For now a field holds the smooth iteration count and the integer iteration class per pixel;
//! it grows into the raw field (architecture §4.2) in later phases. [`PixelRenderer`] picks the
//! tier for a view ([`Tier::for_spacing`]), computes the reference orbit once for the
//! perturbation tiers, and then iterates single pixels.

use std::time::Duration;

use mellow_fractal::{
    BlaTable, Escape, MixedPerturbation, Perturbation, escape_time, escape_time_fast,
};
use mellow_math::{F64Complex, FloatExpComplex};

use crate::reference::{CachedDelta, Reference, ReferenceMode, RenderCache};
use crate::tier::Tier;
use crate::view::View;

/// Cycle-detection tolerance as a fraction of the pixel spacing. Far below one pixel, so slowly
/// escaping points near parabolic boundary points are not mistaken for interior (see
/// [`escape_time_fast`]); attracting cycles converge geometrically, so a small tolerance costs
/// only a few extra iterations. Measured (P2.1): 1e-2 already changes pixels of the seahorse
/// view at zoom 1e2; 1e-4 keeps a 100× margin for about 6% more time than 1e-3.
pub const CYCLE_EPS_PER_PIXEL: f64 = 1e-4;

/// Which direct f64 loop renders the pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DirectKernel {
    /// [`escape_time`]: the plain Phase 1 loop, kept for comparison and benchmarks.
    Plain,
    /// [`escape_time_fast`]: cardioid/bulb test and Brent cycle detection.
    #[default]
    Checked,
}

/// How to render. The default is the fastest correct setup: checked direct kernel, tier by
/// depth, nucleus reference, BLA and interior checks on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderOptions {
    /// Loop of the direct tier.
    pub kernel: DirectKernel,
    /// Tier to use instead of [`Tier::for_spacing`] (for comparisons and tests).
    pub tier: Option<Tier>,
    /// Reference point choice of the perturbation tiers.
    pub reference: ReferenceMode,
    /// BLA steps in the perturbation tiers.
    pub bla: bool,
    /// Interior checks (cycle detection) in the perturbation tiers.
    pub interior: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            kernel: DirectKernel::default(),
            tier: None,
            reference: ReferenceMode::default(),
            bla: true,
            interior: true,
        }
    }
}

/// How a field was rendered.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RenderStats {
    /// The tier used.
    pub tier: Tier,
    /// Precision of the reference orbit in bits (0 for the direct tier).
    pub precision: u32,
    /// Stored reference iterates, `Z_0` included (0 for the direct tier).
    pub reference_len: usize,
    /// Whether the reference point escaped before `max_iter`.
    pub reference_escaped: bool,
    /// Period of a nucleus reference.
    pub period: Option<u32>,
    /// Where the reference lies, in pixels from the view center (imaginary axis up).
    pub reference_offset: (f64, f64),
    /// The reference was kept from an earlier render (see [`RenderCache`]).
    pub reference_reused: bool,
    /// Time spent on the nucleus search and the reference orbit.
    pub reference_time: Duration,
    /// Levels of the BLA table in use (0 without BLA).
    pub bla_levels: usize,
    /// Time spent building the BLA table (0 when a cached one was used).
    pub bla_time: Duration,
}

/// A view prepared for iterating single pixels: tier chosen, reference orbit and BLA table
/// ready (in the [`RenderCache`] it borrows).
#[derive(Debug)]
pub struct PixelRenderer<'a> {
    view: &'a View,
    max_iter: u32,
    options: RenderOptions,
    /// Direct tier: center as `f64`, spacing as `f64`, and the cycle tolerance.
    center: (f64, f64),
    units_per_pixel: f64,
    cycle_eps: f64,
    /// Perturbation tiers: the reference, and `view center − C`.
    reference: Option<&'a Reference>,
    offset: FloatExpComplex,
    stats: RenderStats,
}

impl<'a> PixelRenderer<'a> {
    /// Prepares `view` for iteration with at most `max_iter` steps per pixel (clamped to
    /// [`Field::MAX_ITER_LIMIT`]), reusing what `cache` holds where it fits. The reference
    /// search polls `cancelled`; `None` means it was cancelled.
    #[must_use]
    pub fn new(
        view: &'a View,
        max_iter: u32,
        options: RenderOptions,
        cache: &'a mut RenderCache,
        cancelled: impl Fn() -> bool,
    ) -> Option<Self> {
        let max_iter = max_iter.min(Field::MAX_ITER_LIMIT);
        let tier = options
            .tier
            .unwrap_or_else(|| Tier::for_spacing(view.spacing()));
        let mut stats = RenderStats {
            tier,
            ..RenderStats::default()
        };
        let prep = if tier.is_perturbation() {
            Some(cache.prepare(
                view,
                max_iter,
                tier,
                options.reference,
                options.bla,
                cancelled,
            )?)
        } else {
            None
        };
        let cache: &'a RenderCache = cache;
        let reference = prep.and(cache.reference());
        let mut offset = FloatExpComplex::ZERO;
        if let (Some(prep), Some(r)) = (prep, reference) {
            offset = r.offset_of(view);
            let s = view.spacing();
            let orbit = r.orbit();
            stats.precision = r.bits();
            stats.reference_len = orbit.len();
            stats.reference_escaped = orbit.escaped();
            stats.period = orbit.period();
            stats.reference_offset = ((-offset.re / s).to_f64(), (-offset.im / s).to_f64());
            stats.reference_reused = prep.reused;
            stats.reference_time = prep.reference_time;
            stats.bla_time = prep.bla_time;
            if options.bla {
                stats.bla_levels = match tier {
                    Tier::PerturbF64 => F64Complex::table(r).map_or(0, BlaTable::levels),
                    _ => FloatExpComplex::table(r).map_or(0, BlaTable::levels),
                };
            }
        }
        let units_per_pixel = view.units_per_pixel();
        Some(Self {
            view,
            max_iter,
            options,
            center: view.center_f64(),
            units_per_pixel,
            cycle_eps: CYCLE_EPS_PER_PIXEL * units_per_pixel,
            reference,
            offset,
            stats,
        })
    }

    /// The tier and reference statistics.
    #[must_use]
    pub fn stats(&self) -> &RenderStats {
        &self.stats
    }

    /// The iteration limit in use.
    #[must_use]
    pub fn max_iter(&self) -> u32 {
        self.max_iter
    }

    /// Iterates pixel `(x, y)`.
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> Escape {
        match (self.stats.tier, self.reference) {
            (Tier::PerturbF64, Some(r)) => self.perturb::<F64Complex>(r, x, y),
            (Tier::PerturbFloatExp, Some(r)) => {
                let mixed = MixedPerturbation {
                    floatexp: self.perturbation::<FloatExpComplex>(r),
                    f64: self.perturbation::<F64Complex>(r),
                };
                mixed.pixel(self.view.pixel_delta(x, y) + self.offset, self.max_iter)
            }
            _ => {
                // Same arithmetic as Phase 1's `View::pixel_to_complex`, so direct renders stay
                // bit-identical to the baselines.
                let (dx, dy) = self
                    .view
                    .screen_offset(f64::from(x) + 0.5, f64::from(y) + 0.5);
                let re = self.center.0 + dx * self.units_per_pixel;
                let im = self.center.1 + dy * self.units_per_pixel;
                match self.options.kernel {
                    DirectKernel::Plain => escape_time(re, im, self.max_iter),
                    DirectKernel::Checked => {
                        escape_time_fast(re, im, self.max_iter, self.cycle_eps)
                    }
                }
            }
        }
    }

    fn perturbation<'r, D: CachedDelta>(&self, r: &'r Reference) -> Perturbation<'r, D> {
        Perturbation {
            reference: D::reference(r.orbit()),
            bla: if self.options.bla { D::table(r) } else { None },
            interior: self.options.interior,
        }
    }

    fn perturb<D: CachedDelta>(&self, r: &Reference, x: u32, y: u32) -> Escape {
        let dc = D::from_floatexp(self.view.pixel_delta(x, y) + self.offset);
        self.perturbation::<D>(r).pixel(dc, self.max_iter)
    }
}

/// Per-pixel iteration results of one render, row-major with row 0 at the top.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Iteration limit the field was rendered with.
    pub max_iter: u32,
    /// Smooth iteration count `μ` per pixel; `f32::NAN` marks interior pixels (did not escape).
    pub mu: Vec<f32>,
    /// Integer class per pixel: the escape index for escaped pixels,
    /// [`Field::PERIODIC`] for proven interior and [`Field::UNRESOLVED`] for pixels that hit
    /// `max_iter`. Used for statistics such as the automatic iteration limit.
    pub iter: Vec<u32>,
    /// Tier and reference orbit used.
    pub stats: RenderStats,
}

impl Field {
    /// `iter` value of a pixel proven interior (cardioid, bulb or attracting cycle).
    pub const PERIODIC: u32 = 0;
    /// `iter` value of a pixel that neither escaped nor was proven interior within `max_iter`.
    pub const UNRESOLVED: u32 = u32::MAX;
    /// Largest usable `max_iter`: one below [`Field::UNRESOLVED`], so an escape index never
    /// collides with it.
    pub const MAX_ITER_LIMIT: u32 = u32::MAX - 1;

    /// The `μ` value of pixel `(x, y)` (`NaN` for interior).
    ///
    /// # Panics
    /// If `(x, y)` lies outside the field.
    #[must_use]
    pub fn mu_at(&self, x: u32, y: u32) -> f32 {
        assert!(
            x < self.width && y < self.height,
            "pixel ({x}, {y}) out of range"
        );
        self.mu[y as usize * self.width as usize + x as usize]
    }

    /// Counts of `(escaped, periodic, unresolved)` pixels.
    #[must_use]
    pub fn class_counts(&self) -> (usize, usize, usize) {
        let mut counts = (0, 0, 0);
        for &n in &self.iter {
            match n {
                Self::PERIODIC => counts.1 += 1,
                Self::UNRESOLVED => counts.2 += 1,
                _ => counts.0 += 1,
            }
        }
        counts
    }
}

/// Iterates every pixel of `view` with the tier its depth calls for, single-threaded and row
/// by row.
#[must_use]
pub fn render_cpu(view: &View, max_iter: u32) -> Field {
    render_cpu_cancellable(view, max_iter, RenderOptions::default(), || false)
        .expect("a render that is never cancelled completes")
}

/// Like [`render_cpu`] with `options`, polling `cancelled` during the reference search and
/// before each pixel, and returning `None` as soon as it reports `true` (per pixel, because one
/// deep row can take seconds).
///
/// `max_iter` is clamped to [`Field::MAX_ITER_LIMIT`].
#[must_use]
pub fn render_cpu_cancellable(
    view: &View,
    max_iter: u32,
    options: RenderOptions,
    cancelled: impl Fn() -> bool,
) -> Option<Field> {
    render_cpu_cached(view, max_iter, options, &mut RenderCache::new(), cancelled)
}

/// Like [`render_cpu_cancellable`], reusing (and updating) the reference and BLA table in
/// `cache`. Interactive frontends keep one cache across frames, so nearby views skip the
/// reference search.
#[must_use]
pub fn render_cpu_cached(
    view: &View,
    max_iter: u32,
    options: RenderOptions,
    cache: &mut RenderCache,
    cancelled: impl Fn() -> bool,
) -> Option<Field> {
    let renderer = PixelRenderer::new(view, max_iter, options, cache, &cancelled)?;
    let len = view.width as usize * view.height as usize;
    let mut mu = Vec::with_capacity(len);
    let mut iter = Vec::with_capacity(len);
    for y in 0..view.height {
        for x in 0..view.width {
            if cancelled() {
                return None;
            }
            // f32 is ample precision for coloring.
            let (m, n) = match renderer.pixel(x, y) {
                Escape::Escaped { iter, mu } => (mu as f32, iter),
                Escape::Periodic { .. } => (f32::NAN, Field::PERIODIC),
                Escape::Interior => (f32::NAN, Field::UNRESOLVED),
            };
            mu.push(m);
            iter.push(n);
        }
    }
    Some(Field {
        width: view.width,
        height: view.height,
        max_iter: renderer.max_iter(),
        mu,
        iter,
        stats: renderer.stats().clone(),
    })
}

/// Iterates only `pixels` of `view` (for comparisons with ground truth), returning the full
/// [`Escape`] of each and the render statistics.
#[must_use]
pub fn render_pixels(
    view: &View,
    max_iter: u32,
    options: RenderOptions,
    pixels: &[(u32, u32)],
) -> (Vec<Escape>, RenderStats) {
    let mut cache = RenderCache::new();
    let renderer =
        PixelRenderer::new(view, max_iter, options, &mut cache, || false).expect("never cancelled");
    let escapes = pixels.iter().map(|&(x, y)| renderer.pixel(x, y)).collect();
    (escapes, renderer.stats().clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bit patterns of μ: interior pixels are NaN, which never compares equal.
    fn bits(f: &Field) -> Vec<u32> {
        f.mu.iter().map(|m| m.to_bits()).collect()
    }

    /// A direct-tier render with `kernel` (forced, so deeper test views stay direct).
    fn render(view: &View, max_iter: u32, kernel: DirectKernel) -> Field {
        let options = RenderOptions {
            kernel,
            tier: Some(Tier::Direct),
            ..RenderOptions::default()
        };
        render_cpu_cancellable(view, max_iter, options, || false).expect("not cancelled")
    }

    #[test]
    fn home_render_has_interior_center_and_escaping_corners() {
        let view = View::home(65, 37);
        let field = render_cpu(&view, 1000);
        assert_eq!(field.mu.len(), 65 * 37);
        assert_eq!(field.iter.len(), 65 * 37);
        assert!(field.mu_at(32, 18).is_nan(), "center should be interior");
        for (x, y) in [(0, 0), (64, 0), (0, 36), (64, 36)] {
            let mu = field.mu_at(x, y);
            assert!(mu.is_finite() && mu > 0.0, "corner ({x}, {y}): mu = {mu}");
        }
    }

    #[test]
    fn cancellable_render_stops_when_asked() {
        use std::cell::Cell;

        let view = View::home(8, 6);
        let full = render(&view, 100, DirectKernel::Checked);
        assert_eq!(bits(&full), bits(&render_cpu(&view, 100)));
        // Cancel after three pixels: the poll runs once per pixel.
        let polls = Cell::new(0);
        let cancelled = render_cpu_cancellable(&view, 100, RenderOptions::default(), || {
            polls.set(polls.get() + 1);
            polls.get() > 3
        });
        assert!(cancelled.is_none());
        assert_eq!(polls.get(), 4);
    }

    #[test]
    fn plain_field_matches_escape_time_per_pixel() {
        let view = View::home(16, 9);
        let field = render(&view, 200, DirectKernel::Plain);
        for (x, y) in [(3, 2), (10, 4), (15, 8)] {
            let (re, im) = view.pixel_to_complex(x, y);
            let expected = match escape_time(re, im, 200) {
                Escape::Escaped { mu, .. } => mu as f32,
                _ => f32::NAN,
            };
            let got = field.mu_at(x, y);
            assert!(got == expected || (got.is_nan() && expected.is_nan()));
        }
        // The plain loop never proves anything interior.
        assert_eq!(field.class_counts().1, 0);
    }

    /// The checked kernel must give the same image as the plain one: identical escaped pixels
    /// (bit for bit), and every plain-interior pixel interior. Views cover the home view, the
    /// seahorse valley at several depths, and the cusp and bulb joint where escapes are slow.
    #[test]
    fn checked_and_plain_fields_agree() {
        let p = (-0.743_643_887_037_158_7, 0.131_825_904_205_311_97);
        let views = [
            (-0.75, 0.0, 1.0, 2000),
            (p.0, p.1, 1e2, 2000),
            (p.0, p.1, 1e6, 5000),
            (p.0, p.1, 1e12, 10_000),
            (0.25, 0.0, 1e3, 50_000),
            (-0.75, 0.0, 1e4, 50_000),
            (-1.754_877_666, 0.0, 1e5, 20_000),
        ];
        for (re, im, zoom, max_iter) in views {
            let view = View::from_f64(re, im, zoom, 96, 54);
            let plain = render(&view, max_iter, DirectKernel::Plain);
            let checked = render(&view, max_iter, DirectKernel::Checked);
            assert_eq!(
                bits(&plain),
                bits(&checked),
                "view ({re}, {im}) zoom {zoom}"
            );
            for (a, b) in plain.iter.iter().zip(&checked.iter) {
                if *a == Field::UNRESOLVED {
                    assert!(*b == Field::UNRESOLVED || *b == Field::PERIODIC);
                } else {
                    assert_eq!(a, b);
                }
            }
        }
    }

    #[test]
    fn class_counts_split_the_field() {
        let view = View::home(64, 36);
        let field = render(&view, 500, DirectKernel::Checked);
        let (escaped, periodic, unresolved) = field.class_counts();
        assert_eq!(escaped + periodic + unresolved, 64 * 36);
        assert!(periodic > 0 && escaped > 0);
        assert_eq!(field.max_iter, 500);
    }

    #[test]
    fn tier_follows_the_depth() {
        let shallow = render_cpu(&View::home(8, 6), 100);
        assert_eq!(shallow.stats.tier, Tier::Direct);
        assert_eq!(shallow.stats.reference_len, 0);

        let zoom: mellow_math::FloatExp = "1e400".parse().unwrap();
        let center = mellow_math::BigComplex::parse("0", "1", 64).unwrap();
        let deep = View::new(center, zoom, 16, 9);
        let field = render_cpu(&deep, 3000);
        let s = &field.stats;
        assert_eq!(s.tier, Tier::PerturbFloatExp);
        assert_eq!((s.reference_len, s.reference_escaped), (3001, false));
        assert_eq!(
            s.precision,
            deep.precision() + crate::reference::REFERENCE_EXTRA_BITS
        );
        // c = i is a Misiurewicz point: everything around it escapes, after ~1100 iterations.
        let (escaped, _, _) = field.class_counts();
        assert_eq!(escaped, 16 * 9);
        assert!(
            field.iter.iter().all(|&n| (1000..1300).contains(&n)),
            "{:?}",
            field.iter
        );
        // The f64 tier sees no pixel offsets at this depth: a flat image.
        let options = RenderOptions {
            tier: Some(Tier::PerturbF64),
            ..RenderOptions::default()
        };
        let flat = render_cpu_cancellable(&deep, 3000, options, || false).unwrap();
        assert!(flat.iter.iter().all(|&n| n == flat.iter[0]));
    }

    #[test]
    fn render_pixels_matches_the_field() {
        let view = View::from_f64(
            -0.743_643_887_037_158_7,
            0.131_825_904_205_311_97,
            1e14,
            12,
            8,
        );
        let field = render_cpu(&view, 5000);
        assert_eq!(field.stats.tier, Tier::PerturbF64);
        let (escapes, stats) =
            render_pixels(&view, 5000, RenderOptions::default(), &[(3, 2), (11, 7)]);
        assert_eq!(stats.tier, Tier::PerturbF64);
        for (e, (x, y)) in escapes.iter().zip([(3, 2), (11, 7)]) {
            let expected = match e {
                Escape::Escaped { mu, .. } => *mu as f32,
                _ => f32::NAN,
            };
            let got = field.mu_at(x, y);
            assert!(got.to_bits() == expected.to_bits(), "{got} vs {expected}");
        }
    }

    #[test]
    fn deep_render_cancels_during_the_reference() {
        use std::cell::Cell;
        let zoom: mellow_math::FloatExp = "1e100".parse().unwrap();
        let view = View::new(
            mellow_math::BigComplex::parse("0", "0", 64).unwrap(),
            zoom,
            4,
            4,
        );
        // c = 0 never escapes: the reference would run all 10^8 steps if not cancelled.
        let polls = Cell::new(0);
        let r = render_cpu_cancellable(&view, 100_000_000, RenderOptions::default(), || {
            polls.set(polls.get() + 1);
            polls.get() > 2
        });
        assert!(r.is_none());
        assert_eq!(polls.get(), 3);
    }

    #[test]
    fn max_iter_is_clamped_below_the_unresolved_marker() {
        let view = View::home(2, 1);
        let field = render(&view, u32::MAX, DirectKernel::Checked);
        assert_eq!(field.max_iter, Field::MAX_ITER_LIMIT);
    }
}
