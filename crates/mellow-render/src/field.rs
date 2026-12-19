//! The per-pixel result of the iteration stage, before coloring.
//!
//! For now this holds the smooth iteration count and the integer iteration class per pixel; it
//! grows into the raw field (architecture §4.2) in later phases.

use mellow_fractal::{Escape, escape_time, escape_time_fast};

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

/// Iterates every pixel of `view` with the checked direct f64 loop, single-threaded and row by
/// row.
#[must_use]
pub fn render_cpu(view: &View, max_iter: u32) -> Field {
    render_cpu_cancellable(view, max_iter, DirectKernel::Checked, || false)
        .expect("a render that is never cancelled completes")
}

/// Like [`render_cpu`] with a choice of `kernel`, polling `cancelled` before each pixel and
/// returning `None` as soon as it reports `true` (per pixel, because one deep row can take
/// seconds). Used by interactive frontends to drop renders that a newer view superseded.
///
/// `max_iter` is clamped to [`Field::MAX_ITER_LIMIT`].
#[must_use]
pub fn render_cpu_cancellable(
    view: &View,
    max_iter: u32,
    kernel: DirectKernel,
    cancelled: impl Fn() -> bool,
) -> Option<Field> {
    let max_iter = max_iter.min(Field::MAX_ITER_LIMIT);
    let cycle_eps = CYCLE_EPS_PER_PIXEL * view.units_per_pixel();
    let len = view.width as usize * view.height as usize;
    let mut mu = Vec::with_capacity(len);
    let mut iter = Vec::with_capacity(len);
    for y in 0..view.height {
        for x in 0..view.width {
            if cancelled() {
                return None;
            }
            let (re, im) = view.pixel_to_complex(x, y);
            let escape = match kernel {
                DirectKernel::Plain => escape_time(re, im, max_iter),
                DirectKernel::Checked => escape_time_fast(re, im, max_iter, cycle_eps),
            };
            // f32 is ample precision for coloring.
            let (m, n) = match escape {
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
        max_iter,
        mu,
        iter,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bit patterns of μ: interior pixels are NaN, which never compares equal.
    fn bits(f: &Field) -> Vec<u32> {
        f.mu.iter().map(|m| m.to_bits()).collect()
    }

    fn render(view: &View, max_iter: u32, kernel: DirectKernel) -> Field {
        render_cpu_cancellable(view, max_iter, kernel, || false).expect("not cancelled")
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
        let cancelled = render_cpu_cancellable(&view, 100, DirectKernel::Checked, || {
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
            let view = View {
                center_re: re,
                center_im: im,
                zoom,
                width: 96,
                height: 54,
            };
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
    fn max_iter_is_clamped_below_the_unresolved_marker() {
        let view = View::home(2, 1);
        let field = render(&view, u32::MAX, DirectKernel::Checked);
        assert_eq!(field.max_iter, Field::MAX_ITER_LIMIT);
    }
}
