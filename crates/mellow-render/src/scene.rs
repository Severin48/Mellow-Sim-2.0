//! Scene files (TOML, decision D10): a view, an iteration limit and a palette, saved with full
//! precision so a deep location can be shared and rendered again.
//!
//! ```toml
//! description = "c = i, a Misiurewicz point"
//! source = "exact; always detailed"
//! center_re = "0"
//! center_im = "1"
//! zoom = "1e1000"        # magnification: visible height 3e-1000
//! width = 1280
//! height = 720
//! max_iter = "auto"      # or a count such as 10000
//! palette = "default"
//! ```
//!
//! Coordinates and zoom are strings, because TOML floats are `f64`. See architecture §7.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use mellow_math::{Big, BigComplex, FloatExp, precision_for_spacing};
use serde::{Deserialize, Serialize};

use crate::color::CosinePalette;
use crate::field::Field;
use crate::view::View;

/// Largest accepted image side, to catch typos before a huge allocation.
pub const MAX_SIDE: u32 = 32_768;

/// The iteration limit of a scene: a count, or `auto` (picked from preview renders).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaxIter {
    /// A fixed count, `1..=Field::MAX_ITER_LIMIT`.
    Fixed(u32),
    /// Chosen automatically (see `suggest_max_iter`).
    Auto,
}

impl FromStr for MaxIter {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.trim().eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        let n: u32 = s
            .trim()
            .parse()
            .map_err(|e| format!("expected a count or `auto`, got `{s}`: {e}"))?;
        Self::fixed(n)
    }
}

impl MaxIter {
    /// A fixed count, checked against `1..=Field::MAX_ITER_LIMIT`.
    ///
    /// # Errors
    /// If `n` is out of range.
    pub fn fixed(n: u32) -> Result<Self, String> {
        if (1..=Field::MAX_ITER_LIMIT).contains(&n) {
            Ok(Self::Fixed(n))
        } else {
            Err(format!(
                "max iterations must be 1..={}, got {n}",
                Field::MAX_ITER_LIMIT
            ))
        }
    }
}

impl fmt::Display for MaxIter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fixed(n) => write!(f, "{n}"),
            Self::Auto => f.write_str("auto"),
        }
    }
}

/// A location to render: view (center, zoom, size), iteration limit, palette, and notes.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    /// What and where; the center has the precision the depth needs.
    pub view: View,
    /// Iteration limit.
    pub max_iter: MaxIter,
    /// Palette name (see [`CosinePalette::by_name`]).
    pub palette: String,
    /// Free text: what the scene shows or tests.
    pub description: String,
    /// Free text: where the location comes from.
    pub source: String,
}

/// Error from loading or saving a scene.
#[derive(Debug, thiserror::Error)]
pub enum SceneError {
    /// Reading or writing the file failed.
    #[error("{path}: {source}")]
    Io {
        /// The file.
        path: PathBuf,
        /// The cause.
        source: std::io::Error,
    },
    /// The file is not valid scene TOML.
    #[error("invalid scene TOML: {0}")]
    Toml(#[from] toml::de::Error),
    /// A value is out of range or malformed.
    #[error("invalid scene: {0}")]
    Invalid(String),
}

/// The file layout. Field order is the order in saved files.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SceneFile {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    description: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    source: String,
    center_re: String,
    center_im: String,
    zoom: String,
    width: u32,
    height: u32,
    max_iter: MaxIterRepr,
    #[serde(default = "default_palette")]
    palette: String,
}

/// `max_iter` in a file: an integer, or the string `"auto"`.
#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged)]
enum MaxIterRepr {
    Count(u32),
    Word(String),
}

fn default_palette() -> String {
    CosinePalette::DEFAULT_NAME.to_owned()
}

impl Scene {
    /// A scene of `view` with the default palette and no notes.
    #[must_use]
    pub fn new(view: View, max_iter: MaxIter) -> Self {
        Self {
            view,
            max_iter,
            palette: default_palette(),
            description: String::new(),
            source: String::new(),
        }
    }

    /// Parses scene TOML.
    ///
    /// # Errors
    /// If the TOML is malformed or a value is invalid (unknown keys, bad numbers, sizes out
    /// of `1..=MAX_SIDE`, a zoom that is not positive).
    pub fn from_toml(text: &str) -> Result<Self, SceneError> {
        let file: SceneFile = toml::from_str(text)?;
        let invalid = SceneError::Invalid;
        for (name, side) in [("width", file.width), ("height", file.height)] {
            if !(1..=MAX_SIDE).contains(&side) {
                return Err(invalid(format!(
                    "{name} must be 1..={MAX_SIDE}, got {side}"
                )));
            }
        }
        let zoom: FloatExp = file
            .zoom
            .parse()
            .map_err(|e| invalid(format!("zoom: {e}")))?;
        let positive = zoom.partial_cmp(&FloatExp::ZERO) == Some(std::cmp::Ordering::Greater);
        if !positive || !zoom.mantissa().is_finite() {
            return Err(invalid(format!(
                "zoom must be positive, got `{}`",
                file.zoom
            )));
        }
        let spacing = crate::view::spacing(zoom, file.height);
        let center = BigComplex::<Big>::parse(
            &file.center_re,
            &file.center_im,
            precision_for_spacing(spacing),
        )
        .map_err(|e| invalid(format!("center: {e}")))?;
        let max_iter = match file.max_iter {
            MaxIterRepr::Count(n) => MaxIter::fixed(n),
            MaxIterRepr::Word(w) => w.parse(),
        }
        .map_err(|e| invalid(format!("max_iter: {e}")))?;
        Ok(Self {
            view: View::new(center, zoom, file.width, file.height),
            max_iter,
            palette: file.palette,
            description: file.description,
            source: file.source,
        })
    }

    /// The scene as TOML, with the center in full precision.
    #[must_use]
    pub fn to_toml(&self) -> String {
        let file = SceneFile {
            description: self.description.clone(),
            source: self.source.clone(),
            center_re: format_big(&self.view.center.re, None),
            center_im: format_big(&self.view.center.im, None),
            zoom: tidy_decimal(&self.view.zoom.to_string()),
            width: self.view.width,
            height: self.view.height,
            max_iter: match self.max_iter {
                MaxIter::Fixed(n) => MaxIterRepr::Count(n),
                MaxIter::Auto => MaxIterRepr::Word("auto".to_owned()),
            },
            palette: self.palette.clone(),
        };
        toml::to_string(&file).expect("a scene always serializes")
    }

    /// Reads a scene file.
    ///
    /// # Errors
    /// If the file cannot be read or is not a valid scene.
    pub fn load(path: &Path) -> Result<Self, SceneError> {
        let text = std::fs::read_to_string(path).map_err(|source| SceneError::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::from_toml(&text)
    }

    /// Writes the scene to `path`, creating missing parent directories.
    ///
    /// # Errors
    /// If the directory or file cannot be written.
    pub fn save(&self, path: &Path) -> Result<(), SceneError> {
        let io = |source| SceneError::Io {
            path: path.to_owned(),
            source,
        };
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(io)?;
        }
        std::fs::write(path, self.to_toml()).map_err(io)
    }
}

/// `x` as a tidy decimal literal like the ones in scene files (`-0.75`, `1.5e-1000`), with at
/// most `max_digits` significant digits (truncated) or, for `None`, every digit of its
/// precision.
#[must_use]
pub fn format_big(x: &Big, max_digits: Option<usize>) -> String {
    let full = x.to_string();
    let Some(max) = max_digits else {
        return tidy_decimal(&full);
    };
    let (mantissa, exponent) = full.split_at(full.find(['e', 'E']).unwrap_or(full.len()));
    let mut kept = 0;
    let short: String = mantissa
        .chars()
        .filter(|c| {
            if c.is_ascii_digit() {
                kept += 1;
                kept <= max
            } else {
                true
            }
        })
        .collect();
    tidy_decimal(&format!("{short}{exponent}"))
}

/// Exponents in this range are written out in plain notation (`-0.75`, not `-7.5e-1`).
const PLAIN_EXPONENTS: std::ops::RangeInclusive<i64> = -10..=10;

/// Tidies a decimal literal for scene files and logs: removes trailing zeros of the mantissa
/// and writes small exponents in plain notation. `-7.5000e-1` → `-0.75`, `1.000e1000` →
/// `1e1000`, `0.0` → `0`. Literals it does not understand are returned unchanged.
#[must_use]
pub fn tidy_decimal(s: &str) -> String {
    let (mantissa, exponent) = match s.find(['e', 'E']) {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => (s, "0"),
    };
    let Ok(exponent) = exponent.parse::<i64>() else {
        return s.to_owned();
    };
    let (sign, digits) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa.strip_prefix('+').unwrap_or(mantissa)),
    };
    let (int, frac) = digits.split_once('.').unwrap_or((digits, ""));
    if int.is_empty() && frac.is_empty()
        || !(int.bytes().chain(frac.bytes())).all(|b| b.is_ascii_digit())
    {
        return s.to_owned();
    }
    // All digits with the decimal point after `point` of them.
    let all = format!("{int}{frac}");
    let point = i64::try_from(int.len())
        .unwrap_or(i64::MAX)
        .saturating_add(exponent);
    let lead = all.len() - all.trim_start_matches('0').len();
    let all = all.trim_matches('0');
    if all.is_empty() {
        return "0".to_owned();
    }
    // Position of the point relative to the first significant digit.
    let point = point - i64::try_from(lead).unwrap_or(0);
    let n = i64::try_from(all.len()).unwrap_or(i64::MAX);
    if PLAIN_EXPONENTS.contains(&(point - 1)) {
        let plain = if point <= 0 {
            format!(
                "0.{}{all}",
                "0".repeat(usize::try_from(-point).unwrap_or(0))
            )
        } else if point >= n {
            format!(
                "{all}{}",
                "0".repeat(usize::try_from(point - n).unwrap_or(0))
            )
        } else {
            let (a, b) = all.split_at(usize::try_from(point).unwrap_or(0));
            format!("{a}.{b}")
        };
        return format!("{sign}{plain}");
    }
    let (first, rest) = all.split_at(1);
    let dot = if rest.is_empty() { "" } else { "." };
    format!("{sign}{first}{dot}{rest}e{}", point - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mellow_math::BigFloat;

    /// Centers equal to a tiny fraction of a pixel.
    fn same_location(a: &View, b: &View) {
        let (dx, dy) = a.pixel_offset_of(b);
        assert!(dx.abs() < 1e-9 && dy.abs() < 1e-9, "{dx} {dy}");
        assert!(((a.zoom / b.zoom).to_f64() - 1.0).abs() < 1e-11);
        assert_eq!((a.width, a.height), (b.width, b.height));
    }

    #[test]
    fn parses_a_documented_scene() {
        let text = r#"
            description = "c = i"
            center_re = "0"
            center_im = "1"
            zoom = "1e1000"
            width = 64
            height = 36
            max_iter = "auto"
        "#;
        let s = Scene::from_toml(text).unwrap();
        assert_eq!(s.max_iter, MaxIter::Auto);
        assert_eq!(s.palette, "default");
        assert_eq!(s.description, "c = i");
        assert!(s.view.precision() >= 3392);
        assert!(s.view.center.re.is_zero() && s.view.center.im.to_f64() == 1.0);
        assert!((s.view.zoom.log2() - 1000.0 * 10f64.log2()).abs() < 1e-9);
    }

    #[test]
    fn round_trips_shallow_and_deep() {
        let mut deep = View::from_f64(-0.75, 0.1, 1.0, 640, 360);
        for _ in 0..330 {
            deep.zoom_at(400.3, 100.9, 10.0);
        }
        let views = [View::home(1280, 720), deep];
        for (view, max_iter) in views.into_iter().zip([MaxIter::Fixed(1000), MaxIter::Auto]) {
            let mut scene = Scene::new(view, max_iter);
            scene.source = "test".into();
            let text = scene.to_toml();
            let back = Scene::from_toml(&text).unwrap();
            same_location(&scene.view, &back.view);
            assert_eq!(back.max_iter, max_iter);
            assert_eq!(back.source, "test");
            // Printing again gives the same text.
            assert_eq!(back.to_toml(), text);
        }
        let home = Scene::new(View::home(8, 8), MaxIter::Fixed(5)).to_toml();
        assert!(home.contains("center_re = \"-0.75\""), "{home}");
        assert!(home.contains("zoom = \"1\""), "{home}");
        assert!(home.contains("max_iter = 5"), "{home}");
    }

    #[test]
    fn rejects_bad_values() {
        let base = |extra: &str| {
            format!(
                "center_re = \"0\"\ncenter_im = \"0\"\nzoom = \"1\"\nwidth = 8\nheight = 8\n\
                 max_iter = 100\n{extra}"
            )
        };
        assert!(Scene::from_toml(&base("")).is_ok());
        assert!(
            Scene::from_toml(&base("colour = 1")).is_err(),
            "unknown key"
        );
        for (key, bad) in [
            ("zoom", "\"0\""),
            ("zoom", "\"-1\""),
            ("zoom", "\"x\""),
            ("width", "0"),
            ("height", "40000"),
            ("max_iter", "0"),
            ("max_iter", "\"lots\""),
            ("center_re", "\"1.2.3\""),
        ] {
            let text = base("").replace(
                &format!("{key} = {}", default_of(key)),
                &format!("{key} = {bad}"),
            );
            assert!(Scene::from_toml(&text).is_err(), "{key} = {bad}");
        }
    }

    fn default_of(key: &str) -> &'static str {
        match key {
            "zoom" => "\"1\"",
            "center_re" => "\"0\"",
            "width" | "height" => "8",
            _ => "100",
        }
    }

    #[test]
    fn save_and_load_a_file() {
        let dir = std::env::temp_dir().join(format!("mellow-scene-{}", std::process::id()));
        let path = dir.join("sub").join("s.toml");
        let scene = Scene::new(View::from_f64(0.25, -0.5, 1e9, 32, 16), MaxIter::Fixed(77));
        scene.save(&path).unwrap();
        let back = Scene::load(&path).unwrap();
        same_location(&scene.view, &back.view);
        assert!(matches!(
            Scene::load(&dir.join("missing.toml")),
            Err(SceneError::Io { .. })
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn max_iter_strings() {
        assert_eq!("1000".parse(), Ok(MaxIter::Fixed(1000)));
        assert_eq!(" AUTO ".parse(), Ok(MaxIter::Auto));
        assert!("0".parse::<MaxIter>().is_err());
        assert!("4294967295".parse::<MaxIter>().is_err());
        assert!("lots".parse::<MaxIter>().is_err());
        assert_eq!(MaxIter::Auto.to_string(), "auto");
        assert_eq!(MaxIter::Fixed(5).to_string(), "5");
    }

    #[test]
    fn formats_big_numbers() {
        use mellow_math::BigFloat;
        let x = Big::parse("-0.743643887037158704752191506114774", 256).unwrap();
        assert_eq!(format_big(&x, Some(6)), "-0.743643");
        assert!(format_big(&x, None).starts_with("-0.74364388703715870475219150611477"));
        let deep = Big::parse("1.25e-1000", 3392).unwrap();
        assert_eq!(format_big(&deep, Some(10)), "1.25e-1000");
        assert_eq!(format_big(&Big::parse("0", 64).unwrap(), Some(5)), "0");
        assert_eq!(format_big(&Big::parse("1", 3392).unwrap(), Some(5)), "1");
    }

    #[test]
    fn tidy_decimals() {
        assert_eq!(tidy_decimal("-7.5000e-1"), "-0.75");
        assert_eq!(tidy_decimal("1.000000000000000e1000"), "1e1000");
        assert_eq!(tidy_decimal("-1.2500e-1000"), "-1.25e-1000");
        assert_eq!(tidy_decimal("0.0"), "0");
        assert_eq!(tidy_decimal("0.000e-5"), "0");
        assert_eq!(tidy_decimal("1e0"), "1");
        assert_eq!(tidy_decimal("120"), "120");
        assert_eq!(tidy_decimal("1.2e6"), "1200000");
        assert_eq!(tidy_decimal("1.25e11"), "1.25e11");
        assert_eq!(tidy_decimal("3e-11"), "3e-11");
        assert_eq!(tidy_decimal("3e-10"), "0.0000000003");
        assert_eq!(tidy_decimal("+0.0125"), "0.0125");
        assert_eq!(tidy_decimal("NaN"), "NaN");
        // Values survive the round trip.
        for x in [
            "-7.4364388703715870475e-1",
            "1.31825904205311970493e-1",
            "9.99e10",
        ] {
            let a: f64 = x.parse().unwrap();
            let b: f64 = tidy_decimal(x).parse().unwrap();
            assert_eq!(a, b, "{x}");
        }
    }
}
