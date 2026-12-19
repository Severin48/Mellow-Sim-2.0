//! [`BigFloat`] backed by `dashu-float` (`FBig` in base 2, round half to even).

use std::fmt;
use std::str::FromStr;

use dashu_float::round::mode::HalfEven;
use dashu_float::{Context, DBig, FBig, Repr};

use super::{BigFloat, ParseBigFloatError, check_decimal};
use crate::FloatExp;

type Inner = FBig<HalfEven, 2>;

/// A `dashu-float` binary float. A D9 candidate; see [`super::Big`] for the default.
#[derive(Clone, Debug, PartialEq, PartialOrd)]
pub struct DashuFloat(Inner);

fn bits_usize(bits: u32) -> usize {
    usize::try_from(bits).expect("precision fits usize")
}

impl fmt::Display for DashuFloat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0.to_decimal().value())
    }
}

impl BigFloat for DashuFloat {
    const NAME: &'static str = "dashu";

    fn with_precision(bits: u32) -> Self {
        Self(Inner::from_repr(
            Repr::zero(),
            Context::new(bits_usize(bits)),
        ))
    }

    fn from_f64(x: f64, bits: u32) -> Self {
        let v = Inner::try_from(x).expect("from_f64 needs a finite value");
        Self(v.with_precision(bits_usize(bits)).value())
    }

    fn parse(s: &str, bits: u32) -> Result<Self, ParseBigFloatError> {
        let t = check_decimal(s)?;
        let t = t.strip_prefix('+').unwrap_or(t);
        let d = DBig::from_str(t).map_err(|_| ParseBigFloatError(s.to_owned()))?;
        let b = d.with_base_and_precision::<2>(bits_usize(bits)).value();
        Ok(Self(b.with_rounding::<HalfEven>()))
    }

    fn precision(&self) -> u32 {
        u32::try_from(self.0.precision()).unwrap_or(u32::MAX)
    }

    fn set_precision(&mut self, bits: u32) {
        self.0 = self.0.clone().with_precision(bits_usize(bits)).value();
    }

    fn add(&self, rhs: &Self) -> Self {
        Self(&self.0 + &rhs.0)
    }

    fn sub(&self, rhs: &Self) -> Self {
        Self(&self.0 - &rhs.0)
    }

    fn mul(&self, rhs: &Self) -> Self {
        Self(&self.0 * &rhs.0)
    }

    fn square(&self) -> Self {
        Self(self.0.sqr())
    }

    fn mul_int(&self, k: i64) -> Self {
        Self(&self.0 * k)
    }

    fn mul_pow2(&self, k: i32) -> Self {
        Self(self.0.clone() << isize::try_from(k).expect("i32 fits isize"))
    }

    fn neg(&self) -> Self {
        Self(-self.0.clone())
    }

    fn is_zero(&self) -> bool {
        let r = self.0.repr();
        r.is_pos_zero() || r.is_neg_zero()
    }

    fn to_floatexp(&self) -> FloatExp {
        if self.is_zero() {
            return FloatExp::ZERO;
        }
        let repr = self.0.repr();
        let (_, words) = repr.significand().as_sign_words();
        let Some(&last) = words.last() else {
            return FloatExp::ZERO;
        };
        // The top 64 significant bits, and how many bits lie below them.
        let lz = last.leading_zeros();
        let (top, below) = match words.len() {
            1 => (last, 0),
            n => {
                let next = words[n - 2];
                let top = if lz == 0 {
                    last
                } else {
                    (last << lz) | (next >> (64 - lz))
                };
                (top, (n - 1) * 64 - lz as usize)
            }
        };
        let exp = repr.exponent().saturating_add_unsigned(below);
        let exp = i32::try_from(exp).unwrap_or(if exp < 0 { i32::MIN } else { i32::MAX });
        // Rounds the 64 bits to 53 (nearest).
        #[allow(clippy::cast_precision_loss)]
        let m = FloatExp::new(top as f64, exp);
        if self.0 < Inner::ZERO { -m } else { m }
    }
}
