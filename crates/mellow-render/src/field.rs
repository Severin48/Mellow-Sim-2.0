//! The per-pixel result of the iteration stage, before coloring.
//!
//! For now this holds only the smooth iteration count; it grows into the raw field
//! (architecture §4.2) in later phases.

use mellow_fractal::{Escape, escape_time};

use crate::view::View;

/// Per-pixel iteration results of one render, row-major with row 0 at the top.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Smooth iteration count `μ` per pixel; `f32::NAN` marks interior pixels (did not escape).
    pub mu: Vec<f32>,
}

impl Field {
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
}

/// Iterates every pixel of `view` with the direct f64 escape-time loop, single-threaded and row
/// by row. This is the Phase 1 reference renderer that later backends are measured against.
#[must_use]
pub fn render_cpu(view: &View, max_iter: u32) -> Field {
    render_cpu_cancellable(view, max_iter, || false)
        .expect("a render that is never cancelled completes")
}

/// Like [`render_cpu`], but polls `cancelled` before each pixel and returns `None` as soon as
/// it reports `true` (per pixel, because one deep row can take seconds). Used by interactive
/// frontends to drop renders that a newer view superseded.
#[must_use]
pub fn render_cpu_cancellable(
    view: &View,
    max_iter: u32,
    cancelled: impl Fn() -> bool,
) -> Option<Field> {
    let mut mu = Vec::with_capacity(view.width as usize * view.height as usize);
    for y in 0..view.height {
        for x in 0..view.width {
            if cancelled() {
                return None;
            }
            let (re, im) = view.pixel_to_complex(x, y);
            // f32 is ample precision for coloring.
            mu.push(match escape_time(re, im, max_iter) {
                Escape::Escaped { mu, .. } => mu as f32,
                Escape::Interior => f32::NAN,
            });
        }
    }
    Some(Field {
        width: view.width,
        height: view.height,
        mu,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn home_render_has_interior_center_and_escaping_corners() {
        let view = View::home(65, 37);
        let field = render_cpu(&view, 1000);
        assert_eq!(field.mu.len(), 65 * 37);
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
        let full = render_cpu_cancellable(&view, 100, || false).expect("not cancelled");
        // Compare bit patterns: interior pixels are NaN, which never compares equal.
        let bits = |f: &Field| f.mu.iter().map(|m| m.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&full), bits(&render_cpu(&view, 100)));
        // Cancel after three pixels: the poll runs once per pixel.
        let polls = Cell::new(0);
        let cancelled = render_cpu_cancellable(&view, 100, || {
            polls.set(polls.get() + 1);
            polls.get() > 3
        });
        assert!(cancelled.is_none());
        assert_eq!(polls.get(), 4);
    }

    #[test]
    fn field_matches_escape_time_per_pixel() {
        let view = View::home(16, 9);
        let field = render_cpu(&view, 200);
        for (x, y) in [(3, 2), (10, 4), (15, 8)] {
            let (re, im) = view.pixel_to_complex(x, y);
            let expected = match escape_time(re, im, 200) {
                Escape::Escaped { mu, .. } => mu as f32,
                Escape::Interior => f32::NAN,
            };
            let got = field.mu_at(x, y);
            assert!(got == expected || (got.is_nan() && expected.is_nan()));
        }
    }
}
