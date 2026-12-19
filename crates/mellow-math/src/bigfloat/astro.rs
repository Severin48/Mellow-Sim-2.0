//! [`BigFloat`] backed by `astro-float` (round half to even).

use std::fmt;

use astro_float::{Consts, Radix, RoundingMode, Sign};

use super::{BigFloat, ParseBigFloatError, check_decimal};
use crate::FloatExp;

type Inner = astro_float::BigFloat;

const RM: RoundingMode = RoundingMode::ToEven;

/// An `astro-float` binary float. A D9 candidate; see [`super::Big`] for the default.
///
/// `astro-float` rounds precisions up to whole 64-bit words.
#[derive(Clone, Debug, PartialEq, PartialOrd)]
pub struct AstroFloat(Inner);

fn bits_usize(bits: u32) -> usize {
    usize::try_from(bits).expect("precision fits usize")
}

/// A constants cache for parsing and printing (neither needs a cached constant for radix 10
/// conversion at the precisions used here, but the API asks for one).
fn consts() -> Consts {
    Consts::new().expect("astro-float constants cache")
}

impl AstroFloat {
    /// Precision of a binary operation's result: the larger operand precision.
    fn prec2(&self, rhs: &Self) -> usize {
        self.prec().max(rhs.prec())
    }

    /// The allocated mantissa length. `astro_float::BigFloat::precision` counts only the
    /// significant bits instead, which is 0 for zero (and an operation at precision 0 gives NaN).
    fn prec(&self) -> usize {
        self.0.mantissa_max_bit_len().unwrap_or(64).max(64)
    }
}

impl fmt::Display for AstroFloat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0.format(Radix::Dec, RM, &mut consts()) {
            Ok(s) => f.write_str(&s),
            Err(_) => f.write_str("NaN"),
        }
    }
}

impl BigFloat for AstroFloat {
    const NAME: &'static str = "astro";

    fn with_precision(bits: u32) -> Self {
        Self(Inner::new(bits_usize(bits)))
    }

    fn from_f64(x: f64, bits: u32) -> Self {
        assert!(x.is_finite(), "from_f64 needs a finite value");
        Self(Inner::from_f64(x, bits_usize(bits)))
    }

    fn parse(s: &str, bits: u32) -> Result<Self, ParseBigFloatError> {
        let t = check_decimal(s)?;
        let t = t.strip_prefix('+').unwrap_or(t);
        let v = Inner::parse(t, Radix::Dec, bits_usize(bits), RM, &mut consts());
        if v.is_nan() {
            return Err(ParseBigFloatError(s.to_owned()));
        }
        Ok(Self(v))
    }

    fn precision(&self) -> u32 {
        u32::try_from(self.prec()).unwrap_or(u32::MAX)
    }

    fn set_precision(&mut self, bits: u32) {
        // Only fails on allocation errors, which `Vec` would turn into an abort anyway.
        self.0
            .set_precision(bits_usize(bits), RM)
            .expect("astro-float set_precision");
    }

    fn add(&self, rhs: &Self) -> Self {
        Self(self.0.add(&rhs.0, self.prec2(rhs), RM))
    }

    fn sub(&self, rhs: &Self) -> Self {
        Self(self.0.sub(&rhs.0, self.prec2(rhs), RM))
    }

    fn mul(&self, rhs: &Self) -> Self {
        Self(self.0.mul(&rhs.0, self.prec2(rhs), RM))
    }

    fn square(&self) -> Self {
        Self(self.0.mul(&self.0, self.prec(), RM))
    }

    fn mul_int(&self, k: i64) -> Self {
        Self(self.0.mul(&Inner::from_i64(k, 64), self.prec(), RM))
    }

    fn mul_pow2(&self, k: i32) -> Self {
        let mut v = self.0.clone();
        if let Some(e) = v.exponent()
            && !v.is_zero()
        {
            v.set_exponent(e.saturating_add(k));
        }
        Self(v)
    }

    fn neg(&self) -> Self {
        Self(self.0.neg())
    }

    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    fn to_floatexp(&self) -> FloatExp {
        if self.0.is_inf() {
            let inf = FloatExp::from_f64(f64::INFINITY);
            return if self.0.is_inf_neg() { -inf } else { inf };
        }
        let Some((words, _, sign, e, _)) = self.0.as_raw_parts() else {
            return FloatExp::from_f64(f64::NAN);
        };
        let Some(&top) = words.last() else {
            return FloatExp::ZERO;
        };
        // value = 0.top… · 2^e = top · 2^(e − 64); the u64 → f64 cast rounds to nearest.
        #[allow(clippy::cast_precision_loss)]
        let m = FloatExp::new(top as f64, e.saturating_sub(64));
        if sign == Sign::Neg { -m } else { m }
    }
}
