//! Precision tiers: which iteration method renders a view, chosen from its pixel spacing in this
//! one place (architecture §3.1, Phase 2 conventions).

use std::fmt;
use std::str::FromStr;

use mellow_math::FloatExp;

/// Direct `f64` iteration is used while the pixel spacing is above this.
///
/// Direct iteration rounds `c` and every iterate relative to `|z|`, about `2⁻⁵³ / spacing`
/// pixels per step, and orbits near a minibrot take thousands of steps. Measured against ground
/// truth around the seahorse point (P2.3, `tier_survey` in `tests/scenes_ground_truth.rs`), its
/// worst `|Δμ|` grows about 10× per decade of zoom: 4e-3 at spacing 4e-8, 0.024 at 4e-9 (above
/// the 0.01 criterion), wrong iteration counts at 4e-12. Perturbation stays below 1e-5 at every
/// depth. 1e-7 keeps a 5× margin (expected `|Δμ|` about 2e-3). The Phase 2 plan started from
/// 1e-12.
pub const DIRECT_MIN_SPACING: f64 = 1e-7;

/// Perturbation with `f64` deltas is used while the pixel spacing is above this; below it the
/// deltas approach the `f64` limit of about 1e-308 and [`FloatExp`] takes over.
pub const F64_DELTA_MIN_SPACING: f64 = 1e-290;

/// An iteration method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Tier {
    /// Plain `z ← z² + c` in `f64` per pixel (with interior checks).
    #[default]
    Direct,
    /// Perturbation around one BigFloat reference orbit, `f64` deltas, rebasing.
    PerturbF64,
    /// Perturbation around one BigFloat reference orbit, [`FloatExp`] deltas (switching to
    /// `f64` steps where `δz` allows), rebasing.
    PerturbFloatExp,
}

impl Tier {
    /// All tiers, shallowest first.
    pub const ALL: [Self; 3] = [Self::Direct, Self::PerturbF64, Self::PerturbFloatExp];

    /// The tier for a view with pixel spacing `spacing`.
    #[must_use]
    pub fn for_spacing(spacing: FloatExp) -> Self {
        let s = spacing.abs();
        if s > FloatExp::from_f64(DIRECT_MIN_SPACING) {
            Self::Direct
        } else if s > FloatExp::from_f64(F64_DELTA_MIN_SPACING) {
            Self::PerturbF64
        } else {
            Self::PerturbFloatExp
        }
    }

    /// `true` for the perturbation tiers (they need a reference orbit).
    #[must_use]
    pub fn is_perturbation(self) -> bool {
        self != Self::Direct
    }

    /// Short name, also accepted by [`Tier::from_str`]: `direct`, `f64`, `floatexp`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::PerturbF64 => "f64",
            Self::PerturbFloatExp => "floatexp",
        }
    }

    /// A human-readable description for overlays and logs.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Direct => "direct f64",
            Self::PerturbF64 => "perturbation, f64 deltas",
            Self::PerturbFloatExp => "perturbation, FloatExp deltas",
        }
    }
}

impl fmt::Display for Tier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Tier {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|t| t.name().eq_ignore_ascii_case(s.trim()))
            .ok_or_else(|| format!("unknown tier `{s}` (expected direct, f64 or floatexp)"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thresholds() {
        let t = |s: &str| Tier::for_spacing(s.parse().unwrap());
        assert_eq!(t("4e-3"), Tier::Direct);
        assert_eq!(t("1.1e-7"), Tier::Direct);
        assert_eq!(t("1e-7"), Tier::PerturbF64);
        assert_eq!(t("1e-12"), Tier::PerturbF64);
        assert_eq!(t("1e-200"), Tier::PerturbF64);
        assert_eq!(t("1e-290"), Tier::PerturbFloatExp);
        assert_eq!(t("1e-1000"), Tier::PerturbFloatExp);
        assert!(!Tier::Direct.is_perturbation() && Tier::PerturbF64.is_perturbation());
    }

    #[test]
    fn names_round_trip() {
        for t in Tier::ALL {
            assert_eq!(t.name().parse::<Tier>(), Ok(t));
            assert_eq!(t.to_string(), t.name());
        }
        assert_eq!(" FloatExp ".parse::<Tier>(), Ok(Tier::PerturbFloatExp));
        assert!("bla".parse::<Tier>().is_err());
    }
}
