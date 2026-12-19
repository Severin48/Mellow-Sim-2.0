//! `FloatExp`: an `f64` mantissa with a separate `i32` binary exponent, for values far outside
//! the `f64` range (perturbation deltas below 1e-308, zoom factors beyond 1e308).
//!
//! See `documentation/architecture.md` §3.1.

use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::str::FromStr;

/// Mask of the 11 exponent bits of an `f64`.
const F64_EXP_MASK: u64 = 0x7ff << 52;
/// Exponent bias of an `f64`.
const F64_EXP_BIAS: i32 = 1023;
/// An addend whose exponent is this many binary orders below the other one is dropped: it lies
/// below the last mantissa bit (53 bits, plus margin for the rounding of the larger one).
const ADD_CUTOFF: i32 = 64;

/// `2^k` as an `f64`, exactly, for `k` in `[-1022, 1023]` (the normal range).
fn exp2i(k: i32) -> f64 {
    debug_assert!(
        (-1022..=1023).contains(&k),
        "exp2i({k}) out of the normal range"
    );
    // Truncation is fine: the range check above keeps the biased exponent in [1, 2046].
    #[allow(clippy::cast_sign_loss)]
    let biased = (k + F64_EXP_BIAS) as u64;
    f64::from_bits(biased << 52)
}

/// An extended-range float `m · 2^e`.
///
/// After every operation the mantissa is normalized: `1 ≤ |m| < 2`, or `m = 0` with `e = 0`.
/// Normalizing is a bit extraction (no division), cheap enough to do eagerly. The exponent
/// saturates at the `i32` limits, i.e. about 10^±646 million, which no zoom reaches.
/// Infinite or `NaN` mantissas pass through unchanged (they only arise from such inputs).
///
/// Equality and ordering compare values, as for `f64`.
#[derive(Debug, Clone, Copy)]
pub struct FloatExp {
    m: f64,
    e: i32,
}

impl FloatExp {
    /// The value 0.
    pub const ZERO: Self = Self { m: 0.0, e: 0 };
    /// The value 1.
    pub const ONE: Self = Self { m: 1.0, e: 0 };

    /// The value `m · 2^e`, normalized. `m` may be any `f64`, including subnormals.
    #[must_use]
    pub fn new(m: f64, e: i32) -> Self {
        if m == 0.0 {
            return Self::ZERO;
        }
        let bits = m.to_bits();
        // The 11-bit field always fits an i32.
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let biased = ((bits & F64_EXP_MASK) >> 52) as i32;
        if biased == 0x7ff {
            // Infinity or NaN.
            return Self { m, e };
        }
        if biased == 0 {
            // Subnormal: scale into the normal range first.
            return Self::new(m * exp2i(64), e.saturating_sub(64));
        }
        let m = f64::from_bits((bits & !F64_EXP_MASK) | ((F64_EXP_BIAS as u64) << 52));
        Self {
            m,
            e: e.saturating_add(biased - F64_EXP_BIAS),
        }
    }

    /// The exact value of `x` (`f64` → `FloatExp` never rounds).
    #[must_use]
    pub fn from_f64(x: f64) -> Self {
        Self::new(x, 0)
    }

    /// The nearest `f64`. Saturates to ±∞ above `f64::MAX` and to ±0 below the smallest
    /// subnormal.
    #[must_use]
    pub fn to_f64(self) -> f64 {
        if self.e > F64_EXP_BIAS {
            return self.m * f64::INFINITY;
        }
        if self.e >= -1022 {
            return self.m * exp2i(self.e);
        }
        if self.e < -1080 {
            return self.m * 0.0;
        }
        // Subnormal result: two exact steps, the second one rounds once.
        self.m * exp2i(self.e + 64) * exp2i(-64)
    }

    /// The normalized mantissa: `1 ≤ |m| < 2`, or 0.
    #[must_use]
    pub fn mantissa(self) -> f64 {
        self.m
    }

    /// The binary exponent `e` of `m · 2^e`.
    #[must_use]
    pub fn exponent(self) -> i32 {
        self.e
    }

    /// `true` for the value 0.
    #[must_use]
    pub fn is_zero(self) -> bool {
        self.m == 0.0
    }

    /// The absolute value.
    #[must_use]
    pub fn abs(self) -> Self {
        Self {
            m: self.m.abs(),
            e: self.e,
        }
    }

    /// The square, `self · self`.
    #[must_use]
    pub fn sqr(self) -> Self {
        Self::new(self.m * self.m, self.e.saturating_mul(2))
    }

    /// `self · 2^k`, exact.
    #[must_use]
    pub fn mul_pow2(self, k: i32) -> Self {
        if self.m == 0.0 {
            return self;
        }
        Self {
            m: self.m,
            e: self.e.saturating_add(k),
        }
    }

    /// The square root (`NaN` for negative values).
    #[must_use]
    pub fn sqrt(self) -> Self {
        if self.e % 2 == 0 {
            Self::new(self.m.sqrt(), self.e / 2)
        } else {
            // Odd exponent: move one factor 2 into the mantissa (e − 1 is even).
            Self::new((2.0 * self.m).sqrt(), (self.e - 1) / 2)
        }
    }

    /// The larger of two values (`self` if they compare equal or unordered).
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        if other > self { other } else { self }
    }

    /// The smaller of two values (`self` if they compare equal or unordered).
    #[must_use]
    pub fn min(self, other: Self) -> Self {
        if other < self { other } else { self }
    }

    /// `log₂|self|` (−∞ for 0).
    #[must_use]
    pub fn log2(self) -> f64 {
        self.m.abs().log2() + f64::from(self.e)
    }

    /// `self^k` by repeated squaring (about `2·log₂|k|` roundings).
    #[must_use]
    pub fn powi(self, k: i64) -> Self {
        let mut base = self;
        let mut n = k.unsigned_abs();
        let mut acc = Self::ONE;
        while n > 0 {
            if n & 1 == 1 {
                acc = acc * base;
            }
            base = base.sqr();
            n >>= 1;
        }
        if k < 0 { Self::ONE / acc } else { acc }
    }
}

impl Default for FloatExp {
    fn default() -> Self {
        Self::ZERO
    }
}

impl From<f64> for FloatExp {
    fn from(x: f64) -> Self {
        Self::from_f64(x)
    }
}

impl Neg for FloatExp {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            m: -self.m,
            e: self.e,
        }
    }
}

impl Add for FloatExp {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        if rhs.m == 0.0 {
            return self;
        }
        if self.m == 0.0 {
            return rhs;
        }
        let d = self.e.saturating_sub(rhs.e);
        if d > ADD_CUTOFF {
            self
        } else if d < -ADD_CUTOFF {
            rhs
        } else if d >= 0 {
            // Scaling by 2^-d is exact: |m| ≥ 1 and d ≤ 64 stay far from the subnormals.
            Self::new(self.m + rhs.m * exp2i(-d), self.e)
        } else {
            Self::new(self.m * exp2i(d) + rhs.m, rhs.e)
        }
    }
}

impl Sub for FloatExp {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul for FloatExp {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.m * rhs.m, self.e.saturating_add(rhs.e))
    }
}

impl Div for FloatExp {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self::new(self.m / rhs.m, self.e.saturating_sub(rhs.e))
    }
}

impl PartialEq for FloatExp {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(Ordering::Equal)
    }
}

impl PartialOrd for FloatExp {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        // The difference of two normalized values is exact in sign: the aligned addend is
        // scaled exactly and a rounded nonzero sum never rounds to zero or flips sign.
        (*self - *other).m.partial_cmp(&0.0)
    }
}

impl fmt::Display for FloatExp {
    /// Decimal scientific notation, e.g. `1.5e-1000`. Values inside the `f64` normal range print
    /// as the shortest round-tripping `f64`; others go through `log10` with the formatter's
    /// precision (default 15 digits after the point). That route loses digits as the decimal
    /// exponent grows: about 12 are exact at 10^±1000, about 7 near the `i32` exponent limit.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.m.is_finite() {
            return write!(f, "{}", self.m);
        }
        let x = self.to_f64();
        if x == 0.0 && self.m == 0.0 || x.is_normal() {
            return match f.precision() {
                Some(p) => write!(f, "{x:.p$e}"),
                None => write!(f, "{x:e}"),
            };
        }
        let l = f64::from(self.e) * std::f64::consts::LOG10_2 + self.m.abs().log10();
        let mut k = l.floor();
        let mut d = 10f64.powf(l - k);
        let p = f.precision().unwrap_or(15);
        // Rounding to `p` digits can carry into a new decade (9.99… → 10.0).
        if format!("{d:.p$}").starts_with("10") {
            d /= 10.0;
            k += 1.0;
        }
        let sign = if self.m < 0.0 { "-" } else { "" };
        write!(f, "{sign}{d:.p$}e{k}")
    }
}

/// Error from parsing a [`FloatExp`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseFloatExpError(String);

impl fmt::Display for ParseFloatExpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid FloatExp literal: {}", self.0)
    }
}

impl std::error::Error for ParseFloatExpError {}

/// Splits a decimal literal `[+-]digits[.digits][e[+-]digits]` into its sign, its significant
/// digits (leading zeros removed, at most `max_digits`) and the decimal exponent of the last
/// kept digit, so that `value = sign · digits · 10^exp10`. Shared with the `BigFloat` parsers.
pub(crate) fn split_decimal(s: &str, max_digits: usize) -> Option<(bool, String, i64)> {
    let s = s.trim();
    let (neg, s) = match s.as_bytes().first()? {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    let (mant, exp) = match s.find(['e', 'E']) {
        Some(i) => (&s[..i], s[i + 1..].parse::<i64>().ok()?),
        None => (s, 0),
    };
    let (int, frac) = mant.split_once('.').unwrap_or((mant, ""));
    if int.is_empty() && frac.is_empty()
        || !int.bytes().chain(frac.bytes()).all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let all: String = int.chars().chain(frac.chars()).collect();
    let significant = all.trim_start_matches('0');
    let kept = &significant[..significant.len().min(max_digits)];
    let dropped = i64::try_from(significant.len() - kept.len()).ok()?;
    let frac_len = i64::try_from(frac.len()).ok()?;
    Some((
        neg,
        kept.to_owned(),
        exp.checked_sub(frac_len)?.checked_add(dropped)?,
    ))
}

impl FromStr for FloatExp {
    type Err = ParseFloatExpError;

    /// Parses a decimal literal such as `-1.5e-1000`. Values in the normal `f64` range are
    /// rounded correctly (through `f64` parsing); others have a relative error of about 1e-15
    /// (the digits go through `f64`, the power of ten through [`FloatExp::powi`]).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let err = || ParseFloatExpError(s.to_owned());
        // 17 significant digits determine an f64 uniquely.
        let (neg, digits, exp10) = split_decimal(s, 17).ok_or_else(err)?;
        if digits.is_empty() {
            return Ok(Self::ZERO);
        }
        if let Ok(x) = s.trim().parse::<f64>()
            && x.is_normal()
        {
            return Ok(Self::from_f64(x));
        }
        let m: f64 = digits.parse().map_err(|_| err())?;
        let v = Self::from_f64(m) * Self::from_f64(10.0).powi(exp10);
        Ok(if neg { -v } else { v })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fe(s: &str) -> FloatExp {
        s.parse().unwrap()
    }

    /// Relative difference of two FloatExps.
    fn rel(a: FloatExp, b: FloatExp) -> f64 {
        ((a - b) / b).abs().to_f64()
    }

    #[test]
    fn normalizes() {
        let x = FloatExp::new(6.0, 0);
        assert_eq!((x.mantissa(), x.exponent()), (1.5, 2));
        let x = FloatExp::new(-0.75, 10);
        assert_eq!((x.mantissa(), x.exponent()), (-1.5, 9));
        let x = FloatExp::new(f64::MIN_POSITIVE / 8.0, 0); // subnormal
        assert_eq!((x.mantissa(), x.exponent()), (1.0, -1025));
        assert!(FloatExp::new(0.0, 77).is_zero());
        assert_eq!(FloatExp::new(-0.0, 5).exponent(), 0);
    }

    #[test]
    fn f64_round_trips() {
        for x in [
            1.0,
            -1.0,
            0.1,
            3.0e300,
            -2.5e-300,
            5e-324,
            f64::MAX,
            f64::MIN_POSITIVE,
            0.0,
        ] {
            assert_eq!(FloatExp::from_f64(x).to_f64(), x, "{x}");
        }
        assert_eq!(FloatExp::new(1.0, 1024).to_f64(), f64::INFINITY);
        assert_eq!(FloatExp::new(-1.0, 5000).to_f64(), f64::NEG_INFINITY);
        assert_eq!(FloatExp::new(1.0, -1100).to_f64(), 0.0);
    }

    #[test]
    fn sqrt_min_max() {
        for x in [4.0, 2.0, 0.5, 1e-300, 3e300, 0.0] {
            assert_eq!(FloatExp::from_f64(x).sqrt().to_f64(), x.sqrt(), "{x}");
        }
        assert!(rel(fe("1e-3000").sqrt(), fe("1e-1500")) < 1e-13);
        // One of x and 2x has an odd binary exponent.
        for s in ["1e-3001", "2e-3001", "8e3001", "1.6e3002"] {
            assert!(rel(fe(s).sqrt().sqr(), fe(s)) < 1e-13, "{s}");
        }
        assert!(FloatExp::from_f64(-1.0).sqrt().mantissa().is_nan());
        let (a, b) = (fe("1e-400"), fe("2e-400"));
        assert_eq!((a.max(b), a.min(b)), (b, a));
        assert_eq!((b.max(a), b.min(a)), (b, a));
    }

    #[test]
    fn far_beyond_f64() {
        let a = fe("1e-5000");
        let p = a * a;
        assert!(rel(p, fe("1e-10000")) < 1e-13);
        let q = fe("1e3000") / fe("1e-3000");
        assert!(rel(q, fe("1e6000")) < 1e-13);
        assert!((q.log2() - 6000.0 * 10f64.log2()).abs() < 1e-6);
        // Sums at extreme exponents.
        let s = fe("3e-5000") + fe("4e-5000");
        assert!(rel(s, fe("7e-5000")) < 1e-14);
        // A negligible addend is dropped.
        assert_eq!(fe("1e-5000") + fe("1e-6000"), fe("1e-5000"));
    }

    #[test]
    fn signs_and_zero() {
        let a = fe("-2e-400");
        assert!(a < FloatExp::ZERO);
        assert!(-a > FloatExp::ZERO);
        assert_eq!(a.abs(), -a);
        assert!((a - a).is_zero());
        assert_eq!(a * FloatExp::ZERO, FloatExp::ZERO);
        assert_eq!(FloatExp::ZERO + a, a);
        assert!(fe("1e-400") > fe("-1e400"));
        assert!(fe("1e-400") < fe("2e-400"));
        assert!(fe("1e400") > fe("9e399"));
        assert!(rel(a.sqr(), fe("4e-800")) < 1e-15);
    }

    #[test]
    fn matches_f64_in_range() {
        // A deterministic pseudo-random sweep (LCG) over a wide range of magnitudes.
        let mut s: u64 = 0x1234_5678_9abc_def0;
        let mut next = || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            // Top 53 bits as a uniform [0, 1).
            #[allow(clippy::cast_precision_loss)]
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            (u - 0.5) * 2.0 * 10f64.powf((u * 200.0) - 100.0)
        };
        for _ in 0..10_000 {
            let (x, y) = (next(), next());
            let (a, b) = (FloatExp::from_f64(x), FloatExp::from_f64(y));
            assert_eq!((a * b).to_f64(), x * y);
            assert_eq!((a / b).to_f64(), x / y);
            assert_eq!((a + b).to_f64(), x + y, "{x} + {y}");
            assert_eq!((a - b).to_f64(), x - y);
            assert_eq!(a.sqr().to_f64(), x * x);
            assert_eq!(a < b, x < y);
            assert_eq!(a == b, x == y);
        }
    }

    #[test]
    fn display_and_parse() {
        assert_eq!(fe("1.5").to_string(), "1.5e0");
        assert_eq!(format!("{:.3}", fe("-1.5e-1000")), "-1.500e-1000");
        assert_eq!(format!("{:.2}", fe("9.999e-5000")), "1.00e-4999");
        assert_eq!(fe("0.000").to_string(), "0e0");
        // Long digit strings and leading zeros keep their scale.
        assert!(rel(fe(&format!("0.{}12e-5", "0".repeat(400))), fe("1.2e-406")) < 1e-15);
        assert!(
            rel(
                fe("123456789012345678901234567890"),
                fe("1.2345678901234568e29")
            ) < 1e-15
        );
        assert_eq!(fe("+2.5E3").to_f64(), 2500.0);
        // In the f64 range parsing is correctly rounded, so Display prints the literal back.
        for lit in ["1e300", "1e-300", "3.3e-15", "0.1"] {
            assert_eq!(fe(lit).to_f64(), lit.parse::<f64>().unwrap(), "{lit}");
        }
        assert_eq!(fe("1e300").to_string(), "1e300");
        for bad in ["", "e5", ".", "1.2.3", "abc", "1e", "--1"] {
            assert!(bad.parse::<FloatExp>().is_err(), "{bad:?}");
        }
        // Round trip through Display at full precision.
        let x = fe("-3.14159265358979e-123456");
        assert!(rel(fe(&format!("{x:.15}")), x) < 1e-9);
    }
}
