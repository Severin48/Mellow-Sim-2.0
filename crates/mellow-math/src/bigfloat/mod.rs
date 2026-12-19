//! Arbitrary-precision floats: the [`BigFloat`] trait, which holds exactly what reference orbits
//! and ground truth need, its candidate implementations, and the default backend [`Big`].
//!
//! See `documentation/architecture.md` §3.1 and decision D9 in §9.

use std::fmt;

use crate::FloatExp;

mod astro;
mod dashu;

pub use astro::AstroFloat;
pub use dashu::DashuFloat;

/// The default arbitrary-precision type (decision D9 in `documentation/architecture.md` §9).
pub type Big = AstroFloat;

/// Extra bits beyond `log2(1/spacing)` for view centers and reference orbits.
pub const GUARD_BITS: u32 = 64;

/// Precision in bits for a view with pixel spacing `spacing`: `log2(1/spacing) + 64`, rounded
/// up to a multiple of 64 (whole limbs), and at least 64.
#[must_use]
pub fn precision_for_spacing(spacing: FloatExp) -> u32 {
    let depth = (-spacing.abs().log2()).max(0.0).ceil();
    // Depths are far below u32::MAX bits (FloatExp exponents are i32).
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let bits = depth as u32 + GUARD_BITS;
    bits.div_ceil(64) * 64
}

/// An arbitrary-precision binary float with a per-value precision in bits.
///
/// Binary operations return a value with the larger precision of the two operands, rounded to
/// nearest. The trait is deliberately small: it covers the reference orbit and ground-truth
/// iteration (`z ← z² + c`), parsing and printing view centers, and conversion to the f64 and
/// [`FloatExp`] types the pixels use.
pub trait BigFloat:
    Clone + fmt::Debug + fmt::Display + PartialEq + PartialOrd + Send + Sync + 'static
{
    /// Short backend name for benchmarks and logs.
    const NAME: &'static str;

    /// The value 0 with a precision of `bits`.
    fn with_precision(bits: u32) -> Self;

    /// The exact value of `x` with a precision of `bits` (≥ 53 keeps it exact).
    ///
    /// # Panics
    /// If `x` is not finite.
    fn from_f64(x: f64, bits: u32) -> Self;

    /// Parses a decimal literal like `-0.743643887037158704752191506114774` or `1.5e-1000`,
    /// rounded to `bits`.
    ///
    /// # Errors
    /// If `s` is not a decimal literal.
    fn parse(s: &str, bits: u32) -> Result<Self, ParseBigFloatError>;

    /// Precision in bits. Backends may round it up to whole limbs.
    fn precision(&self) -> u32;

    /// Changes the precision to `bits`, rounding to nearest when it shrinks.
    fn set_precision(&mut self, bits: u32);

    /// `self + rhs`.
    #[must_use]
    fn add(&self, rhs: &Self) -> Self;

    /// `self − rhs`.
    #[must_use]
    fn sub(&self, rhs: &Self) -> Self;

    /// `self · rhs`.
    #[must_use]
    fn mul(&self, rhs: &Self) -> Self;

    /// `self²` (backends may use a faster squaring).
    #[must_use]
    fn square(&self) -> Self;

    /// `self · k` for a small integer `k`.
    #[must_use]
    fn mul_int(&self, k: i64) -> Self;

    /// `self · 2^k`, exact.
    #[must_use]
    fn mul_pow2(&self, k: i32) -> Self;

    /// `−self`.
    #[must_use]
    fn neg(&self) -> Self;

    /// `true` for ±0.
    fn is_zero(&self) -> bool;

    /// The value as a [`FloatExp`] (rounded to 53 bits, never overflows).
    fn to_floatexp(&self) -> FloatExp;

    /// The nearest `f64`, saturating like [`FloatExp::to_f64`].
    fn to_f64(&self) -> f64 {
        self.to_floatexp().to_f64()
    }

    /// The exact value of `x` with a precision of `bits` (≥ 53 keeps it exact), at any
    /// exponent. Used to move view centers by pixel offsets far below the `f64` range.
    ///
    /// # Panics
    /// If `x` is not finite.
    fn from_floatexp(x: FloatExp, bits: u32) -> Self {
        Self::from_f64(x.mantissa(), bits).mul_pow2(x.exponent())
    }
}

/// Error from [`BigFloat::parse`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseBigFloatError(pub(crate) String);

impl fmt::Display for ParseBigFloatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid decimal literal: {}", self.0)
    }
}

impl std::error::Error for ParseBigFloatError {}

/// Checks that `s` is a plain decimal literal (sign, digits, point, `e` exponent), so that every
/// backend accepts and rejects the same strings.
pub(crate) fn check_decimal(s: &str) -> Result<&str, ParseBigFloatError> {
    let t = s.trim();
    if crate::floatexp::split_decimal(t, usize::MAX).is_some() {
        Ok(t)
    } else {
        Err(ParseBigFloatError(s.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PI_50: &str = "3.14159265358979323846264338327950288419716939937510";

    /// The same checks for every backend.
    fn backend_contract<B: BigFloat>() {
        let bits = 256;
        let a = B::from_f64(1.5, bits);
        let b = B::from_f64(-0.25, bits);
        assert_eq!(a.add(&b).to_f64(), 1.25);
        assert_eq!(a.sub(&b).to_f64(), 1.75);
        assert_eq!(a.mul(&b).to_f64(), -0.375);
        assert_eq!(b.square().to_f64(), 0.0625);
        assert_eq!(a.mul_int(-3).to_f64(), -4.5);
        assert_eq!(a.mul_pow2(-3).to_f64(), 0.1875);
        assert_eq!(a.neg().to_f64(), -1.5);
        assert!(a > b && b < B::with_precision(bits));
        assert_eq!(a, B::from_f64(1.5, 64));
        assert!(B::with_precision(bits).is_zero());
        assert!(a.sub(&a).is_zero());
        assert!(a.precision() >= bits);
        // Zeros keep their precision, so arithmetic on them stays at that precision.
        let zero = B::parse("0", bits).unwrap();
        assert!(zero.precision() >= bits && B::with_precision(bits).precision() >= bits);
        assert!(a.sub(&a).precision() >= bits);
        let tiny = B::from_f64(1.0, bits).mul_pow2(-200);
        assert!(
            !zero
                .add(&B::from_floatexp(tiny.to_floatexp(), zero.precision()))
                .is_zero()
        );

        // Precision beyond f64: (1 + 2^-200)² − 1 = 2^-199 + 2^-400.
        let tiny = B::from_f64(1.0, bits).mul_pow2(-200);
        let one = B::from_f64(1.0, bits);
        let x = one.add(&tiny).square().sub(&one);
        let expected = 2f64.powi(-199);
        assert!(
            (x.to_f64() - expected).abs() <= expected * 1e-15,
            "{}",
            x.to_f64()
        );
        // ... but not at 128 bits, where 2^-200 is below the last bit.
        let one_128 = B::from_f64(1.0, 128);
        assert!(
            one_128
                .add(&B::from_f64(1.0, 128).mul_pow2(-200))
                .sub(&one_128)
                .is_zero()
        );

        // Decimal parsing, deep exponents and FloatExp conversion.
        let pi = B::parse(PI_50, 192).unwrap();
        assert_eq!(pi.to_f64(), std::f64::consts::PI);
        let deep = B::parse("-1.5e-1000", 128).unwrap();
        let fe = deep.to_floatexp();
        assert!((fe.log2() - (1.5f64.log2() - 1000.0 * 10f64.log2())).abs() < 1e-9);
        assert!(fe < FloatExp::ZERO);
        assert_eq!(deep.to_f64(), -0.0);
        assert!(B::parse("1e5000", 64).unwrap().to_f64().is_infinite());
        for bad in ["", "x", "1.2.3", "1e", "0x10"] {
            assert!(B::parse(bad, 64).is_err(), "{} accepted {bad:?}", B::NAME);
        }

        // Display prints a decimal that parses back to the same value.
        let back = B::parse(&pi.to_string(), 192).unwrap();
        let diff = back.sub(&pi).to_floatexp();
        assert!(diff.is_zero() || diff.log2() < -180.0, "{} vs {}", back, pi);

        // from_floatexp is exact far below f64.
        let x: FloatExp = "-1.25e-700".parse().unwrap();
        assert_eq!(B::from_floatexp(x, 128).to_floatexp(), x);
        assert!(B::from_floatexp(FloatExp::ZERO, 128).is_zero());

        // set_precision rounds.
        let mut p = pi.clone();
        p.set_precision(64);
        assert!(p.precision() < 192);
        assert_eq!(p.to_f64(), std::f64::consts::PI);
    }

    #[test]
    fn dashu_contract() {
        backend_contract::<DashuFloat>();
    }

    #[test]
    fn astro_contract() {
        backend_contract::<AstroFloat>();
    }

    /// Both backends give bit-identical z² + c orbits for a few hundred steps at 256 bits.
    #[test]
    fn backends_agree() {
        let bits = 256;
        let c = "-0.743643887037158704752191506114774";
        let (cd, ca) = (
            DashuFloat::parse(c, bits).unwrap(),
            AstroFloat::parse(c, bits).unwrap(),
        );
        let (mut zd, mut za) = (
            DashuFloat::with_precision(bits),
            AstroFloat::with_precision(bits),
        );
        for _ in 0..300 {
            zd = zd.square().add(&cd);
            za = za.square().add(&ca);
        }
        let (fd, fa) = (zd.to_floatexp(), za.to_floatexp());
        assert_eq!(fd, fa);
    }

    #[test]
    fn precision_rule() {
        assert_eq!(precision_for_spacing(FloatExp::from_f64(1e-3)), 128);
        assert_eq!(precision_for_spacing(FloatExp::from_f64(3.0)), 64);
        // 1e-300 is about 2^-996.6 → 997 + 64 = 1061 → 1088.
        assert_eq!(precision_for_spacing(FloatExp::from_f64(1e-300)), 1088);
        let deep: FloatExp = "1e-1000".parse().unwrap();
        assert_eq!(precision_for_spacing(deep), 3392);
    }
}
