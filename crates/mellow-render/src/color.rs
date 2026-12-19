//! Coloring: maps a [`Field`] to RGBA8 pixels.
//!
//! Phase 1 uses a single cosine palette (Inigo Quilez): `a + b·cos(2π(c·t + d))` per channel,
//! with `t = ln(1 + μ)·k`. The logarithm keeps the color bands evenly spaced from shallow to
//! deep zooms, where `μ` grows by orders of magnitude.

use std::f32::consts::TAU;

use crate::field::Field;

/// A cosine palette: per channel `a + b·cos(2π(c·t + d))`, with `t = ln(1 + μ)·scale`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosinePalette {
    /// Offset (mean brightness) per RGB channel.
    pub a: [f32; 3],
    /// Amplitude per RGB channel.
    pub b: [f32; 3],
    /// Frequency per RGB channel.
    pub c: [f32; 3],
    /// Phase per RGB channel.
    pub d: [f32; 3],
    /// `k` in `t = ln(1 + μ)·k`: how many palette cycles per e-fold of `μ`.
    pub scale: f32,
}

impl CosinePalette {
    /// The default palette: all palette constants live here.
    pub const DEFAULT: Self = Self {
        a: [0.5, 0.5, 0.5],
        b: [0.5, 0.5, 0.5],
        c: [1.0, 1.0, 1.0],
        d: [0.0, 0.10, 0.20],
        scale: 1.0,
    };

    /// Name of [`CosinePalette::DEFAULT`] in scene files.
    pub const DEFAULT_NAME: &'static str = "default";

    /// The built-in palette called `name` (scene files refer to palettes by name; TOML palette
    /// files come in Phase 4).
    #[must_use]
    pub fn by_name(name: &str) -> Option<Self> {
        (name == Self::DEFAULT_NAME).then_some(Self::DEFAULT)
    }

    /// RGBA8 color for a smooth iteration count; `NaN` (interior) is opaque black.
    #[must_use]
    pub fn color(&self, mu: f32) -> [u8; 4] {
        if mu.is_nan() {
            return [0, 0, 0, 255];
        }
        // μ can dip below 0 only for points far outside the set (|c| ≳ R); clamp so the
        // logarithm stays defined.
        let t = mu.max(0.0).ln_1p() * self.scale;
        let mut rgba = [0, 0, 0, 255];
        for (i, out) in rgba.iter_mut().take(3).enumerate() {
            let v = self.a[i] + self.b[i] * (TAU * (self.c[i] * t + self.d[i])).cos();
            *out = to_u8(v);
        }
        rgba
    }
}

impl Default for CosinePalette {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Colors every pixel of `field`, returning tightly packed RGBA8 rows (top row first).
///
/// `μ` is measured from the field's smallest escaped `μ`, so the palette spans the same range at
/// every depth: deep views have `μ` in the thousands but vary by only tens across the image,
/// which `ln(1 + μ)` would squeeze into a few percent of one palette cycle.
#[must_use]
pub fn colorize(field: &Field, palette: &CosinePalette) -> Vec<u8> {
    let base = mu_floor(field);
    field
        .mu
        .iter()
        .flat_map(|&mu| palette.color(mu - base))
        .collect()
}

/// The smallest escaped `μ` of `field`, or 0 when nothing escaped.
fn mu_floor(field: &Field) -> f32 {
    let min = field
        .mu
        .iter()
        .copied()
        .filter(|m| m.is_finite())
        .fold(f32::INFINITY, f32::min);
    if min.is_finite() { min } else { 0.0 }
}

/// Maps `[0, 1]` to `0..=255` with rounding, clamping values outside the range.
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interior_is_opaque_black() {
        assert_eq!(CosinePalette::DEFAULT.color(f32::NAN), [0, 0, 0, 255]);
    }

    #[test]
    fn escaped_colors_are_opaque_and_vary() {
        let p = CosinePalette::DEFAULT;
        let colors: Vec<_> = [0.5_f32, 2.0, 10.0, 100.0, 1e4, -3.0]
            .iter()
            .map(|&mu| p.color(mu))
            .collect();
        assert!(colors.iter().all(|c| c[3] == 255));
        assert_ne!(colors[0], colors[1]);
        assert_ne!(colors[2], colors[3]);
    }

    #[test]
    fn colors_change_smoothly_with_mu() {
        let p = CosinePalette::DEFAULT;
        // Steepest slope is at μ = 0: |dv/dμ| ≤ 255·b·2π·c ≈ 801 levels, so 0.8 per 0.001 step.
        let mut prev = p.color(0.0);
        for k in 1..=100_000 {
            let cur = p.color(k as f32 * 0.001);
            for ch in 0..3 {
                assert!(
                    prev[ch].abs_diff(cur[ch]) <= 2,
                    "jump at mu = {}",
                    k as f32 * 0.001
                );
            }
            prev = cur;
        }
    }

    #[test]
    fn colorize_packs_rgba_rows() {
        let field = Field {
            width: 2,
            height: 1,
            max_iter: 10,
            mu: vec![f32::NAN, 3.0],
            iter: vec![Field::UNRESOLVED, 2],
            stats: crate::field::RenderStats::default(),
        };
        let rgba = colorize(&field, &CosinePalette::DEFAULT);
        assert_eq!(rgba.len(), 8);
        assert_eq!(rgba[..4], [0, 0, 0, 255]);
        // The only escaped pixel is the smallest μ: it gets the palette's start color.
        assert_eq!(rgba[4..], CosinePalette::DEFAULT.color(0.0));
    }

    #[test]
    fn deep_fields_use_the_whole_palette() {
        // The same μ spread at depth (thousands) and near the top colors the same.
        let make = |offset: f32| Field {
            width: 3,
            height: 1,
            max_iter: 10_000,
            mu: vec![offset + 1.0, offset + 5.0, offset + 20.0],
            iter: vec![1, 5, 20],
            stats: crate::field::RenderStats::default(),
        };
        let p = CosinePalette::DEFAULT;
        assert_eq!(colorize(&make(2700.0), &p), colorize(&make(1.0), &p));
        assert_eq!(mu_floor(&make(2700.0)), 2701.0);
        let interior = Field {
            mu: vec![f32::NAN; 3],
            ..make(0.0)
        };
        assert_eq!(mu_floor(&interior), 0.0);
    }

    #[test]
    fn to_u8_clamps_and_rounds() {
        assert_eq!(to_u8(-0.5), 0);
        assert_eq!(to_u8(0.0), 0);
        assert_eq!(to_u8(0.5), 128);
        assert_eq!(to_u8(1.0), 255);
        assert_eq!(to_u8(7.0), 255);
    }
}
