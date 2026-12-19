//! The view: which part of the complex plane is shown, and the mapping between screen pixels and
//! complex coordinates.
//!
//! Conventions (Phase 1 plan): zoom 1 shows a visible *height* of [`HOME_HEIGHT`] complex units
//! around [`HOME_CENTER`]; the imaginary axis points up (row 0 is the top); pixel `(x, y)`
//! samples the point at its center `(x + 0.5, y + 0.5)`.
//!
//! The center is an arbitrary-precision [`Big`] number and the zoom a [`FloatExp`], so a view
//! can sit at any depth (architecture §3.1). Pixels are addressed by their offset `δc` from the
//! center, computed without forming the full-precision pixel coordinate; the `f64` helpers
//! serve the shallow direct tier and the GUI.

use mellow_math::{Big, BigComplex, BigFloat, FloatExp, FloatExpComplex, precision_for_spacing};

/// Center of the home view, `(re, im)`.
pub const HOME_CENTER: (f64, f64) = (-0.75, 0.0);

/// Visible height of the home view (zoom 1) in complex units.
pub const HOME_HEIGHT: f64 = 3.0;

/// A rectangular window onto the complex plane, rendered at `width × height` pixels.
///
/// The center's precision follows the depth ([`View::precision`]); the constructors and the
/// navigation methods keep it in step.
#[derive(Debug, Clone, PartialEq)]
pub struct View {
    /// The point at the center of the image.
    pub center: BigComplex<Big>,
    /// Magnification relative to the home view (1 = [`HOME_HEIGHT`] units tall).
    pub zoom: FloatExp,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
}

impl View {
    /// A view of `width × height` pixels around `center` at `zoom`. The center is rounded to
    /// (or extended to) the precision the depth needs.
    #[must_use]
    pub fn new(mut center: BigComplex<Big>, zoom: FloatExp, width: u32, height: u32) -> Self {
        let bits = precision_for_spacing(spacing(zoom, height));
        center.re.set_precision(bits);
        center.im.set_precision(bits);
        Self {
            center,
            zoom,
            width,
            height,
        }
    }

    /// A view around an `f64` center (exact) at an `f64` zoom.
    #[must_use]
    pub fn from_f64(re: f64, im: f64, zoom: f64, width: u32, height: u32) -> Self {
        let zoom = FloatExp::from_f64(zoom);
        let bits = precision_for_spacing(spacing(zoom, height));
        let center = BigComplex::new(Big::from_f64(re, bits), Big::from_f64(im, bits));
        Self::new(center, zoom, width, height)
    }

    /// The home view (the whole set) at the given image size.
    #[must_use]
    pub fn home(width: u32, height: u32) -> Self {
        Self::from_f64(HOME_CENTER.0, HOME_CENTER.1, 1.0, width, height)
    }

    /// Changes the image size, keeping the region (the zoom fixes the visible height) and
    /// adapting the center's precision to the new pixel spacing.
    pub fn set_size(&mut self, width: u32, height: u32) {
        if (width, height) != (self.width, self.height) {
            *self = Self::new(self.center.clone(), self.zoom, width, height);
        }
    }

    /// Size of one pixel in complex units (pixels are square), at any depth.
    #[must_use]
    pub fn spacing(&self) -> FloatExp {
        spacing(self.zoom, self.height)
    }

    /// [`View::spacing`] as `f64` (0 below the `f64` range). Bit-identical to the Phase 1
    /// `3 / (zoom · height)` within that range.
    #[must_use]
    pub fn units_per_pixel(&self) -> f64 {
        self.spacing().to_f64()
    }

    /// Precision in bits that the center and reference orbits need at this depth.
    #[must_use]
    pub fn precision(&self) -> u32 {
        precision_for_spacing(self.spacing())
    }

    /// The center rounded to `f64`.
    #[must_use]
    pub fn center_f64(&self) -> (f64, f64) {
        (self.center.re.to_f64(), self.center.im.to_f64())
    }

    /// Offset in pixels of the screen position `(sx, sy)` from the image center, with the
    /// imaginary axis pointing up. `(0, 0)` is the top-left corner of the image.
    #[must_use]
    pub fn screen_offset(&self, sx: f64, sy: f64) -> (f64, f64) {
        (
            sx - 0.5 * f64::from(self.width),
            0.5 * f64::from(self.height) - sy,
        )
    }

    /// Complex offset `δc` of the screen position `(sx, sy)` from the center, at any depth.
    #[must_use]
    pub fn screen_delta(&self, sx: f64, sy: f64) -> FloatExpComplex {
        let (dx, dy) = self.screen_offset(sx, sy);
        let s = self.spacing();
        FloatExpComplex::new(FloatExp::from_f64(dx) * s, FloatExp::from_f64(dy) * s)
    }

    /// Complex offset `δc` of pixel `(x, y)` (its center) from the view center. Equals the
    /// offset `mellow_fractal::ground_truth::pixel_point` adds.
    #[must_use]
    pub fn pixel_delta(&self, x: u32, y: u32) -> FloatExpComplex {
        self.screen_delta(f64::from(x) + 0.5, f64::from(y) + 0.5)
    }

    /// Complex point at a continuous screen position, rounded to `f64` (for the direct tier
    /// and for display; it cannot resolve pixels below about 1e-16 relative spacing).
    #[must_use]
    pub fn screen_to_complex(&self, sx: f64, sy: f64) -> (f64, f64) {
        let (cx, cy) = self.center_f64();
        let (dx, dy) = self.screen_offset(sx, sy);
        let upp = self.units_per_pixel();
        (cx + dx * upp, cy + dy * upp)
    }

    /// Complex point sampled by pixel `(x, y)`, rounded to `f64` (direct tier).
    #[must_use]
    pub fn pixel_to_complex(&self, x: u32, y: u32) -> (f64, f64) {
        self.screen_to_complex(f64::from(x) + 0.5, f64::from(y) + 0.5)
    }

    /// Multiplies the zoom by `factor` (> 1 zooms in) while keeping the complex point under the
    /// screen position `(sx, sy)` fixed, as when zooming at the mouse cursor. Works at any
    /// depth: the center moves by `offset · (s_old − s_new)` in full precision.
    pub fn zoom_at(&mut self, sx: f64, sy: f64, factor: f64) {
        let (dx, dy) = self.screen_offset(sx, sy);
        let old = self.spacing();
        self.zoom = self.zoom * FloatExp::from_f64(factor);
        let step = old - self.spacing();
        self.move_center(FloatExp::from_f64(dx) * step, FloatExp::from_f64(dy) * step);
    }

    /// Moves the image content by `(dx, dy)` screen pixels, as when dragging it with the mouse
    /// (positive `dx` moves it right, positive `dy` moves it down).
    pub fn pan_pixels(&mut self, dx: f64, dy: f64) {
        let s = self.spacing();
        self.move_center(FloatExp::from_f64(-dx) * s, FloatExp::from_f64(dy) * s);
    }

    /// Where `other`'s center lies relative to this view's center, in this view's pixels
    /// (imaginary axis up). Exact at any depth (the difference is taken in full precision).
    #[must_use]
    pub fn pixel_offset_of(&self, other: &View) -> (f64, f64) {
        let s = self.spacing();
        let d = |a: &Big, b: &Big| (a.sub(b).to_floatexp() / s).to_f64();
        (
            d(&other.center.re, &self.center.re),
            d(&other.center.im, &self.center.im),
        )
    }

    /// Adds `(dre, dim)` to the center after adapting its precision to the current depth.
    fn move_center(&mut self, dre: FloatExp, dim: FloatExp) {
        let bits = self.precision();
        self.center.re.set_precision(bits);
        self.center.im.set_precision(bits);
        self.center.re = self.center.re.add(&Big::from_floatexp(dre, bits));
        self.center.im = self.center.im.add(&Big::from_floatexp(dim, bits));
    }
}

/// Pixel spacing `HOME_HEIGHT / (zoom · height)`.
pub(crate) fn spacing(zoom: FloatExp, height: u32) -> FloatExp {
    FloatExp::from_f64(HOME_HEIGHT) / (zoom * FloatExp::from_f64(f64::from(height)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: (f64, f64), b: (f64, f64), tol: f64) -> bool {
        (a.0 - b.0).abs() <= tol && (a.1 - b.1).abs() <= tol
    }

    #[test]
    fn home_view_is_three_units_tall() {
        let v = View::home(1280, 720);
        assert!((v.units_per_pixel() * 720.0 - HOME_HEIGHT).abs() < 1e-12);
        let top = v.screen_to_complex(640.0, 0.0);
        let bottom = v.screen_to_complex(640.0, 720.0);
        assert!(close(top, (-0.75, 1.5), 1e-12), "{top:?}");
        assert!(close(bottom, (-0.75, -1.5), 1e-12), "{bottom:?}");
        // log2(720 / 3) ≈ 7.9 → 8 + 64 bits, rounded up to 128.
        assert_eq!(v.precision(), 128);
    }

    #[test]
    fn spacing_is_bit_identical_to_phase_1() {
        for (zoom, h) in [(1.0, 720), (1e12, 720), (3.7e5, 1441), (1e-3, 9)] {
            let v = View::from_f64(0.0, 0.0, zoom, 16, h);
            assert_eq!(v.units_per_pixel(), HOME_HEIGHT / (zoom * f64::from(h)));
        }
    }

    #[test]
    fn center_pixel_maps_to_home_center() {
        // Odd size: the middle pixel's center is exactly the view center.
        let v = View::home(65, 37);
        assert!(close(v.pixel_to_complex(32, 18), HOME_CENTER, 1e-12));
        assert!(v.pixel_delta(32, 18).re.is_zero() && v.pixel_delta(32, 18).im.is_zero());
        // Even size: the pixel right of / below the center is half a pixel off.
        let v = View::home(64, 36);
        let half = 0.5 * v.units_per_pixel();
        let p = v.pixel_to_complex(32, 18);
        assert!(close(p, (-0.75 + half, -half), 1e-12), "{p:?}");
        assert_eq!(v.pixel_delta(32, 18).to_f64(), (half, -half));
    }

    #[test]
    fn set_size_keeps_the_region_and_grows_the_precision() {
        // Spacing 3e-57 needs 188 + 64 → 256 bits; at 3000 rows 1e-60 needs 200 + 64 → 320.
        let zoom: FloatExp = "1e57".parse().unwrap();
        let mut v = View::new(BigComplex::parse("0.25", "0", 64).unwrap(), zoom, 1, 1);
        let small = v.precision();
        assert_eq!(small, 256);
        v.set_size(4000, 3000);
        assert_eq!((v.width, v.height), (4000, 3000));
        assert!(v.precision() > small && v.center.re.precision() >= v.precision());
        assert_eq!(v.center_f64(), (0.25, 0.0));
    }

    #[test]
    fn imaginary_axis_points_up() {
        let v = View::home(100, 100);
        assert!(v.pixel_to_complex(50, 0).1 > v.pixel_to_complex(50, 99).1);
        assert!(v.pixel_to_complex(0, 50).0 < v.pixel_to_complex(99, 50).0);
    }

    #[test]
    fn zoom_at_keeps_point_under_cursor_fixed() {
        let mut v = View::home(1280, 720);
        // A deep zoom sequence at varying cursor positions.
        for (i, (sx, sy)) in [
            (100.0, 50.0),
            (1000.5, 700.25),
            (640.0, 360.0),
            (3.0, 719.0),
        ]
        .into_iter()
        .cycle()
        .take(40)
        .enumerate()
        {
            let before = v.screen_to_complex(sx, sy);
            let factor = if i % 7 == 6 { 0.5 } else { 3.0 };
            v.zoom_at(sx, sy, factor);
            let after = v.screen_to_complex(sx, sy);
            // Relative to the pixel size: the error is a tiny fraction of a pixel.
            let tol = 1e-6 * v.units_per_pixel() + 1e-12 * before.0.abs().max(before.1.abs());
            assert!(
                close(before, after, tol),
                "step {i}: {before:?} -> {after:?}"
            );
        }
    }

    /// Every zoom step far below `f64` keeps the point under the cursor fixed to a tiny
    /// fraction of a pixel, measured in full precision, and the precision grows with depth.
    #[test]
    fn deep_zoom_at_stays_exact() {
        let mut v = View::home(1280, 720);
        let (sx, sy) = (1000.25, 100.5);
        let under = |v: &View, bits: u32| {
            let d = v.screen_delta(sx, sy);
            (
                v.center.re.add(&Big::from_floatexp(d.re, bits)),
                v.center.im.add(&Big::from_floatexp(d.im, bits)),
            )
        };
        for step in 0..1100 {
            let mut next = v.clone();
            next.zoom_at(sx, sy, 10.0);
            let bits = next.precision();
            let (a, b) = (under(&v, bits), under(&next, bits));
            let s = next.spacing();
            let err_re = (b.0.sub(&a.0).to_floatexp() / s).to_f64();
            let err_im = (b.1.sub(&a.1).to_floatexp() / s).to_f64();
            // The center is rounded to about 2^-64 of a pixel.
            assert!(
                err_re.abs() < 1e-9 && err_im.abs() < 1e-9,
                "step {step}: {err_re} {err_im}"
            );
            v = next;
        }
        assert!(v.zoom.log2() > 1099.0 * 10f64.log2());
        assert!(v.precision() > 3700, "{}", v.precision());
    }

    #[test]
    fn pan_moves_content_with_the_drag() {
        let mut v = View::home(200, 100);
        let p = v.screen_to_complex(50.0, 50.0);
        v.pan_pixels(30.0, -20.0);
        // The point that was at (50, 50) is now at (80, 30).
        assert!(close(v.screen_to_complex(80.0, 30.0), p, 1e-12));
        v.pan_pixels(-30.0, 20.0);
        assert!(close(v.center_f64(), HOME_CENTER, 1e-12));
    }

    #[test]
    fn pixel_offset_of_works_at_depth() {
        let zoom: FloatExp = "1e500".parse().unwrap();
        let center = BigComplex::parse("0", "1", 64).unwrap();
        let a = View::new(center, zoom, 64, 36);
        let mut b = a.clone();
        b.pan_pixels(-10.0, 4.0);
        let (x, y) = a.pixel_offset_of(&b);
        assert!((x - 10.0).abs() < 1e-9 && (y - 4.0).abs() < 1e-9, "{x} {y}");
        assert!(a.precision() >= 1700);
        assert!(a.center.re.precision() >= a.precision());
    }
}
