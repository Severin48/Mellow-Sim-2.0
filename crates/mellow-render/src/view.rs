//! The view: which part of the complex plane is shown, and the mapping between screen pixels and
//! complex coordinates.
//!
//! Conventions (Phase 1 plan): zoom 1 shows a visible *height* of [`HOME_HEIGHT`] complex units
//! around [`HOME_CENTER`]; the imaginary axis points up (row 0 is the top); pixel `(x, y)`
//! samples the point at its center `(x + 0.5, y + 0.5)`.

/// Center of the home view, `(re, im)`.
pub const HOME_CENTER: (f64, f64) = (-0.75, 0.0);

/// Visible height of the home view (zoom 1) in complex units.
pub const HOME_HEIGHT: f64 = 3.0;

/// A rectangular window onto the complex plane, rendered at `width × height` pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    /// Real part of the point at the center of the image.
    pub center_re: f64,
    /// Imaginary part of the point at the center of the image.
    pub center_im: f64,
    /// Magnification relative to the home view (1 = [`HOME_HEIGHT`] units tall).
    pub zoom: f64,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
}

impl View {
    /// The home view (the whole set) at the given image size.
    #[must_use]
    pub fn home(width: u32, height: u32) -> Self {
        Self {
            center_re: HOME_CENTER.0,
            center_im: HOME_CENTER.1,
            zoom: 1.0,
            width,
            height,
        }
    }

    /// Size of one pixel in complex units (pixels are square).
    #[must_use]
    pub fn units_per_pixel(&self) -> f64 {
        HOME_HEIGHT / (self.zoom * f64::from(self.height))
    }

    /// Complex point at a continuous screen position, where `(0, 0)` is the top-left corner of
    /// the image and `(width, height)` its bottom-right corner. Used for cursor positions.
    #[must_use]
    pub fn screen_to_complex(&self, sx: f64, sy: f64) -> (f64, f64) {
        let upp = self.units_per_pixel();
        (
            self.center_re + (sx - 0.5 * f64::from(self.width)) * upp,
            self.center_im - (sy - 0.5 * f64::from(self.height)) * upp,
        )
    }

    /// Complex point sampled by pixel `(x, y)`: the center of that pixel.
    #[must_use]
    pub fn pixel_to_complex(&self, x: u32, y: u32) -> (f64, f64) {
        self.screen_to_complex(f64::from(x) + 0.5, f64::from(y) + 0.5)
    }

    /// Multiplies the zoom by `factor` (> 1 zooms in) while keeping the complex point under the
    /// screen position `(sx, sy)` fixed, as when zooming at the mouse cursor.
    pub fn zoom_at(&mut self, sx: f64, sy: f64, factor: f64) {
        let (re, im) = self.screen_to_complex(sx, sy);
        self.zoom *= factor;
        let upp = self.units_per_pixel();
        self.center_re = re - (sx - 0.5 * f64::from(self.width)) * upp;
        self.center_im = im + (sy - 0.5 * f64::from(self.height)) * upp;
    }

    /// Moves the image content by `(dx, dy)` screen pixels, as when dragging it with the mouse
    /// (positive `dx` moves it right, positive `dy` moves it down).
    pub fn pan_pixels(&mut self, dx: f64, dy: f64) {
        let upp = self.units_per_pixel();
        self.center_re -= dx * upp;
        self.center_im += dy * upp;
    }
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
    }

    #[test]
    fn center_pixel_maps_to_home_center() {
        // Odd size: the middle pixel's center is exactly the view center.
        let v = View::home(65, 37);
        assert!(close(v.pixel_to_complex(32, 18), HOME_CENTER, 1e-12));
        // Even size: the pixel right of / below the center is half a pixel off.
        let v = View::home(64, 36);
        let half = 0.5 * v.units_per_pixel();
        let p = v.pixel_to_complex(32, 18);
        assert!(close(p, (-0.75 + half, -half), 1e-12), "{p:?}");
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

    #[test]
    fn pan_moves_content_with_the_drag() {
        let mut v = View::home(200, 100);
        let p = v.screen_to_complex(50.0, 50.0);
        v.pan_pixels(30.0, -20.0);
        // The point that was at (50, 50) is now at (80, 30).
        assert!(close(v.screen_to_complex(80.0, 30.0), p, 1e-12));
        v.pan_pixels(-30.0, 20.0);
        assert!(close((v.center_re, v.center_im), HOME_CENTER, 1e-12));
    }
}
