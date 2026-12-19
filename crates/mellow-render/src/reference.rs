//! Reference selection and reuse for the perturbation tiers (architecture §3.5, §4.3): a
//! periodic nucleus near the view when one is found, otherwise the view center; kept in a
//! [`RenderCache`] together with its BLA tables while later views can still use it.

use std::time::{Duration, Instant};

use mellow_fractal::{
    BlaTable, Delta, ReferenceOrbit, ball_period, newton_nucleus, periodic_reference,
    reference_resumable,
};
use mellow_math::{Big, BigComplex, BigFloat, F64Complex, FloatExp, FloatExpComplex};

use crate::tier::Tier;
use crate::view::View;

/// A new reference is computed with this many bits beyond what its view needs, so it stays
/// usable while zooming about 19 decades deeper.
pub const REFERENCE_EXTRA_BITS: u32 = 64;

/// A cached reference is reused while it lies within this many half-diagonals of the view
/// center. Farther away the BLA steps get short (they must cover `|δc|` up to the far corner)
/// and a nucleus search for the new view probably finds a better one.
pub const REUSE_MAX_OFFSET: f64 = 2.0;

/// A nucleus becomes the reference only within this many half-diagonals of the view center
/// (Newton can run to a far neighbor of the same period).
pub const NUCLEUS_MAX_OFFSET: f64 = 1.0;

/// A cached BLA table is rebuilt when the view's `|δc|` bound has shrunk by this factor: its
/// radii would then be needlessly small. A grown bound always rebuilds it.
pub const BLA_REBUILD_RATIO: f64 = 16.0;

/// How the reference point is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReferenceMode {
    /// The view center (the P2.3 behavior).
    Center,
    /// The lowest-period nucleus in the view ([`find_nucleus`]) when one lies within
    /// [`NUCLEUS_MAX_OFFSET`] half-diagonals, else the view center.
    #[default]
    Auto,
}

impl ReferenceMode {
    /// Short name: `center` or `auto`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Center => "center",
            Self::Auto => "auto",
        }
    }
}

impl std::str::FromStr for ReferenceMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "center" => Ok(Self::Center),
            "auto" => Ok(Self::Auto),
            _ => Err(format!(
                "unknown reference mode `{s}` (expected center or auto)"
            )),
        }
    }
}

/// A reference point with its orbit and the BLA tables built for it so far.
#[derive(Debug)]
pub struct Reference {
    point: BigComplex<Big>,
    bits: u32,
    mode: ReferenceMode,
    orbit: ReferenceOrbit,
    /// Last iterate in full precision, to extend a bounded plain orbit.
    z_last: Option<BigComplex<Big>>,
    newton_steps: u32,
    /// In [`ReferenceMode::Auto`], a center reference whose period search ran out of
    /// iterations: the `max_iter` it searched up to. A higher limit searches again.
    search_limit: Option<u32>,
    bla_f64: Option<BlaTable<F64Complex>>,
    bla_floatexp: Option<BlaTable<FloatExpComplex>>,
}

impl Reference {
    /// The reference point `C`.
    #[must_use]
    pub fn point(&self) -> &BigComplex<Big> {
        &self.point
    }

    /// Precision of the orbit in bits.
    #[must_use]
    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// The orbit.
    #[must_use]
    pub fn orbit(&self) -> &ReferenceOrbit {
        &self.orbit
    }

    /// Newton steps the nucleus took (0 for a center reference).
    #[must_use]
    pub fn newton_steps(&self) -> u32 {
        self.newton_steps
    }

    /// `view center − C`: add it to a pixel's offset from the view center to get its `δc`.
    #[must_use]
    pub fn offset_of(&self, view: &View) -> FloatExpComplex {
        view.center.sub(&self.point).to_floatexp()
    }
}

/// The delta types whose BLA tables a [`Reference`] caches.
pub trait CachedDelta: Delta {
    /// The cached table, if built.
    fn table(reference: &Reference) -> Option<&BlaTable<Self>>;
    /// The slot of the cached table.
    fn table_slot(reference: &mut Reference) -> &mut Option<BlaTable<Self>>;
}

impl CachedDelta for F64Complex {
    fn table(reference: &Reference) -> Option<&BlaTable<Self>> {
        reference.bla_f64.as_ref()
    }
    fn table_slot(reference: &mut Reference) -> &mut Option<BlaTable<Self>> {
        &mut reference.bla_f64
    }
}

impl CachedDelta for FloatExpComplex {
    fn table(reference: &Reference) -> Option<&BlaTable<Self>> {
        reference.bla_floatexp.as_ref()
    }
    fn table_slot(reference: &mut Reference) -> &mut Option<BlaTable<Self>> {
        &mut reference.bla_floatexp
    }
}

/// What [`RenderCache::prepare`] did for a view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Preparation {
    /// The cached reference was kept (possibly extended).
    pub reused: bool,
    /// Time spent on the nucleus search and the orbit (0 when reused as is).
    pub reference_time: Duration,
    /// A BLA table was built (the cached one did not fit).
    pub bla_built: bool,
    /// Time spent building it.
    pub bla_time: Duration,
}

/// Reference orbit and BLA tables kept between renders of nearby views. Interactive frontends
/// keep one per render thread; one-off renders use a fresh one.
#[derive(Debug, Default)]
pub struct RenderCache {
    reference: Option<Reference>,
}

impl RenderCache {
    /// An empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The cached reference, if any.
    #[must_use]
    pub fn reference(&self) -> Option<&Reference> {
        self.reference.as_ref()
    }

    /// Drops the cached reference.
    pub fn clear(&mut self) {
        self.reference = None;
    }

    /// Makes the cache hold a reference fit for `view` at `max_iter` (reusing, extending or
    /// replacing the cached one), and with `bla`, the BLA tables `tier` uses (`f64`; for the
    /// FloatExp tier both types, since its pixels also run `f64` steps).
    /// Returns `None` if `cancelled` reported `true` on the way; the cache then stays
    /// consistent (possibly empty).
    ///
    /// # Panics
    /// If `tier` is not a perturbation tier.
    pub fn prepare(
        &mut self,
        view: &View,
        max_iter: u32,
        tier: Tier,
        mode: ReferenceMode,
        bla: bool,
        cancelled: impl Fn() -> bool,
    ) -> Option<Preparation> {
        assert!(tier.is_perturbation(), "{tier} needs no reference");
        let half_diag = half_diagonal(view);
        let start = Instant::now();
        let reusable = self.reference.as_ref().is_some_and(|r| {
            r.mode == mode
                && r.bits >= view.precision()
                && r.search_limit.is_none_or(|limit| max_iter <= limit)
                && r.offset_of(view).norm() <= half_diag * FloatExp::from_f64(REUSE_MAX_OFFSET)
        });
        if !reusable {
            self.reference = None;
            self.reference = Some(compute(view, max_iter, mode, half_diag, &cancelled)?);
        }
        let reference = self.reference.as_mut().expect("set above");
        if reference.orbit.can_extend_to(max_iter) {
            let z = reference
                .z_last
                .as_mut()
                .expect("plain bounded orbits keep their last iterate");
            let done = reference
                .orbit
                .extend(&reference.point, z, max_iter, &cancelled);
            reference.bla_f64 = None;
            reference.bla_floatexp = None;
            if !done {
                return None;
            }
        }
        let reference_time = start.elapsed();
        let start = Instant::now();
        let bla_built = bla && {
            let dc_max = reference.offset_of(view).norm() + half_diag;
            let s = view.spacing();
            match tier {
                Tier::PerturbF64 => ensure_table::<F64Complex>(reference, dc_max, s),
                // FloatExp pixels run f64 steps where they can (`MixedPerturbation`): both.
                _ => {
                    ensure_table::<FloatExpComplex>(reference, dc_max, s)
                        | ensure_table::<F64Complex>(reference, dc_max, s)
                }
            }
        };
        Some(Preparation {
            reused: reusable,
            reference_time,
            bla_built,
            bla_time: start.elapsed(),
        })
    }
}

/// Half the diagonal of `view` in complex units: every pixel lies within it of the center.
fn half_diagonal(view: &View) -> FloatExp {
    let px = 0.5 * f64::from(view.width).hypot(f64::from(view.height));
    view.spacing() * FloatExp::from_f64(px.max(1.0))
}

/// A new reference for `view`: in [`ReferenceMode::Auto`], the nucleus of the lowest period
/// that [`ball_period`] finds in the view (refined by [`newton_nucleus`] to full precision) if
/// it lies within [`NUCLEUS_MAX_OFFSET`] half-diagonals; else the view center.
fn compute(
    view: &View,
    max_iter: u32,
    mode: ReferenceMode,
    half_diag: FloatExp,
    cancelled: &impl Fn() -> bool,
) -> Option<Reference> {
    let bits = view.precision() + REFERENCE_EXTRA_BITS;
    let mut center = view.center.clone();
    center.re.set_precision(bits);
    center.im.set_precision(bits);
    let new = |point, orbit, z_last, newton_steps, search_limit| Reference {
        point,
        bits,
        mode,
        orbit,
        z_last,
        newton_steps,
        search_limit,
        bla_f64: None,
        bla_floatexp: None,
    };
    let mut period_found = false;
    if mode == ReferenceMode::Auto {
        let period = ball_period(&center, half_diag, max_iter, cancelled).ok()?;
        period_found = period.is_some();
        // Newton to full precision: steps below 2^-(bits - 16).
        let tolerance = FloatExp::ONE.mul_pow2(16 - i32::try_from(bits).unwrap_or(i32::MAX));
        let nucleus = match period {
            Some(p) => newton_nucleus(&center, p, tolerance, cancelled)
                .ok()?
                .map(|(c, steps)| (c, p, steps)),
            None => None,
        };
        let limit = half_diag * FloatExp::from_f64(NUCLEUS_MAX_OFFSET);
        if let Some((c, p, steps)) =
            nucleus.filter(|(c, _, _)| c.sub(&center).to_floatexp().norm() <= limit)
        {
            if let Some(orbit) = periodic_reference(&c, p, cancelled) {
                return Some(new(c, orbit, None, steps, None));
            }
            if cancelled() {
                return None;
            }
            log::debug!("nucleus of period {p} escaped; using the center");
        }
    }
    let (orbit, z_last) = reference_resumable(&center, max_iter, cancelled)?;
    // A bounded center without a period may hide one beyond `max_iter`.
    let search_limit =
        (mode == ReferenceMode::Auto && !period_found && !orbit.escaped()).then_some(max_iter);
    Some(new(center, orbit, Some(z_last), 0, search_limit))
}

/// Builds `D`'s BLA table unless the cached one covers `dc_max` and is not too conservative.
/// Returns whether it built one.
fn ensure_table<D: CachedDelta>(
    reference: &mut Reference,
    dc_max: FloatExp,
    spacing: FloatExp,
) -> bool {
    let fits = D::table(reference).is_some_and(|t| {
        t.dc_max() >= dc_max && t.dc_max() <= dc_max * FloatExp::from_f64(BLA_REBUILD_RATIO)
    });
    if !fits {
        let table = BlaTable::new(&reference.orbit, dc_max, spacing);
        *D::table_slot(reference) = Some(table);
    }
    !fits
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: (&str, &str) = (
        "-0.743643887037158704752191506114774",
        "0.131825904205311970493132056385139",
    );

    fn view_at(re: &str, im: &str, zoom: &str, w: u32, h: u32) -> View {
        let zoom: FloatExp = zoom.parse().unwrap();
        let probe = View::new(BigComplex::zero(64), zoom, w, h);
        View::new(
            BigComplex::parse(re, im, probe.precision()).unwrap(),
            zoom,
            w,
            h,
        )
    }

    fn prepare(
        cache: &mut RenderCache,
        view: &View,
        max_iter: u32,
        mode: ReferenceMode,
    ) -> Preparation {
        let tier = Tier::for_spacing(view.spacing());
        cache
            .prepare(view, max_iter, tier, mode, true, || false)
            .unwrap()
    }

    #[test]
    fn auto_mode_finds_the_minibrot_near_p() {
        let view = view_at(P.0, P.1, "1e6", 320, 180);
        let mut cache = RenderCache::new();
        let prep = prepare(&mut cache, &view, 10_000, ReferenceMode::Auto);
        assert!(!prep.reused);
        let r = cache.reference().unwrap();
        let period = r.orbit().period().expect("a periodic reference");
        assert_eq!(r.orbit().len(), period as usize + 1);
        assert!(r.newton_steps() > 0);
        assert!(r.offset_of(&view).norm() <= half_diagonal(&view));
        assert!(r.bits() >= view.precision() + REFERENCE_EXTRA_BITS);
        assert!(F64Complex::table(r).is_some_and(|t| !t.is_empty() || period < 4));
        // Center mode keeps the view center.
        let mut cache = RenderCache::new();
        prepare(&mut cache, &view, 10_000, ReferenceMode::Center);
        let r = cache.reference().unwrap();
        assert!(r.orbit().period().is_none());
        assert!(r.offset_of(&view).norm().is_zero());
    }

    #[test]
    fn nearby_views_reuse_the_reference() {
        let mut cache = RenderCache::new();
        let mut view = view_at("0", "1", "1e50", 64, 36);
        let first = prepare(&mut cache, &view, 1000, ReferenceMode::Center);
        assert!(!first.reused && first.bla_built);
        let len = cache.reference().unwrap().orbit().len();
        // Zoom in 10× near the center, pan a little: same reference.
        view.zoom_at(34.0, 19.0, 10.0);
        view.pan_pixels(3.0, -2.0);
        assert!(prepare(&mut cache, &view, 1000, ReferenceMode::Center).reused);
        // A higher max_iter extends a bounded orbit (c = i is preperiodic).
        assert!(prepare(&mut cache, &view, 3000, ReferenceMode::Center).reused);
        assert_eq!(cache.reference().unwrap().orbit().len(), 3001);
        assert!(len < 3001);
        // Panning far away, switching the mode, or zooming past the precision replaces it.
        let mut far = view.clone();
        far.pan_pixels(500.0, 0.0);
        assert!(!prepare(&mut cache, &far, 1000, ReferenceMode::Center).reused);
        assert!(!prepare(&mut cache, &far, 1000, ReferenceMode::Auto).reused);
        let deeper = view_at("0", "1", "1e100", 64, 36);
        assert!(!prepare(&mut cache, &deeper, 1000, ReferenceMode::Auto).reused);
        cache.clear();
        assert!(cache.reference().is_none());
    }

    #[test]
    fn bla_tables_follow_the_dc_bound() {
        let mut cache = RenderCache::new();
        let mut view = view_at("0", "1", "1e50", 64, 36);
        prepare(&mut cache, &view, 1000, ReferenceMode::Center);
        let dc = |c: &RenderCache| F64Complex::table(c.reference().unwrap()).unwrap().dc_max();
        let first = dc(&cache);
        // Zooming in 2×: the old table still covers the view.
        view.zoom_at(32.0, 18.0, 2.0);
        assert!(!prepare(&mut cache, &view, 1000, ReferenceMode::Center).bla_built);
        assert_eq!(dc(&cache), first);
        // 100× deeper: rebuilt for the smaller bound.
        view.zoom_at(32.0, 18.0, 100.0);
        prepare(&mut cache, &view, 1000, ReferenceMode::Center);
        assert!(dc(&cache) < first);
    }

    #[test]
    fn a_higher_limit_searches_for_a_period_again() {
        // The period-39 minibrot near P: a search up to 30 finds nothing, up to 1000 finds it.
        let view = view_at(
            "-0.743642301657885946118597319433777835873",
            "0.13182651981259472349919301230551915131",
            "4.6e5",
            1280,
            720,
        );
        let mut cache = RenderCache::new();
        prepare(&mut cache, &view, 30, ReferenceMode::Auto);
        assert!(cache.reference().unwrap().orbit().period().is_none());
        assert!(!prepare(&mut cache, &view, 1000, ReferenceMode::Auto).reused);
        assert_eq!(cache.reference().unwrap().orbit().period(), Some(39));
        assert!(prepare(&mut cache, &view, 5000, ReferenceMode::Auto).reused);
    }

    #[test]
    fn modes_parse() {
        assert_eq!("Auto".parse(), Ok(ReferenceMode::Auto));
        assert_eq!(" center ".parse(), Ok(ReferenceMode::Center));
        assert!("nucleus".parse::<ReferenceMode>().is_err());
        assert_eq!(ReferenceMode::default().name(), "auto");
    }

    #[test]
    fn cancelled_preparation_leaves_no_reference() {
        let mut cache = RenderCache::new();
        let view = view_at("0", "0", "1e100", 8, 8);
        let tier = Tier::for_spacing(view.spacing());
        let r = cache.prepare(
            &view,
            100_000_000,
            tier,
            ReferenceMode::Center,
            true,
            || true,
        );
        assert!(r.is_none());
        assert!(cache.reference().is_none());
    }
}
