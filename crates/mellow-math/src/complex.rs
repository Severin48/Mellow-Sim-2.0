//! Complex numbers over `f64`, [`FloatExp`] and any [`BigFloat`], with just the operations the
//! Mandelbrot iteration needs.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::{BigFloat, FloatExp};

/// A complex number with `f64` parts (reference orbits and perturbation deltas in the `f64`
/// range).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct F64Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl F64Complex {
    /// The value 0.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    /// `re + im·i`.
    #[must_use]
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// `|self|²`.
    #[must_use]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// `|re| + |im|`, an upper bound of `|self|` that needs no square (and so cannot underflow
    /// where `|self|` does not).
    #[must_use]
    pub fn norm_l1(self) -> f64 {
        self.re.abs() + self.im.abs()
    }
}

impl Sub for F64Complex {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Add for F64Complex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Mul for F64Complex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl From<FloatExpComplex> for F64Complex {
    /// Rounds both parts to `f64` (saturating, see [`FloatExp::to_f64`]).
    fn from(z: FloatExpComplex) -> Self {
        Self::new(z.re.to_f64(), z.im.to_f64())
    }
}

/// A complex number with [`FloatExp`] parts (extended-range perturbation deltas).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FloatExpComplex {
    /// Real part.
    pub re: FloatExp,
    /// Imaginary part.
    pub im: FloatExp,
}

impl FloatExpComplex {
    /// The value 0.
    pub const ZERO: Self = Self {
        re: FloatExp::ZERO,
        im: FloatExp::ZERO,
    };

    /// `re + im·i`.
    #[must_use]
    pub fn new(re: FloatExp, im: FloatExp) -> Self {
        Self { re, im }
    }

    /// `re + im·i` from `f64` parts.
    #[must_use]
    pub fn from_f64(re: f64, im: f64) -> Self {
        Self::new(FloatExp::from_f64(re), FloatExp::from_f64(im))
    }

    /// The parts as `f64` (saturating, see [`FloatExp::to_f64`]).
    #[must_use]
    pub fn to_f64(self) -> (f64, f64) {
        (self.re.to_f64(), self.im.to_f64())
    }

    /// `self²`.
    #[must_use]
    pub fn sqr(self) -> Self {
        Self::new(
            self.re.sqr() - self.im.sqr(),
            (self.re * self.im).mul_pow2(1),
        )
    }

    /// `|self|²`.
    #[must_use]
    pub fn norm_sqr(self) -> FloatExp {
        self.re.sqr() + self.im.sqr()
    }

    /// `self · k` for a real `k`.
    #[must_use]
    pub fn scale(self, k: FloatExp) -> Self {
        Self::new(self.re * k, self.im * k)
    }

    /// `|self|`.
    #[must_use]
    pub fn norm(self) -> FloatExp {
        self.norm_sqr().sqrt()
    }

    /// `|re| + |im|`, an upper bound of `|self|` that needs no multiplication.
    #[must_use]
    pub fn norm_l1(self) -> FloatExp {
        self.re.abs() + self.im.abs()
    }
}

impl Div for FloatExpComplex {
    type Output = Self;
    /// `self / rhs` (`NaN` parts for `rhs = 0`).
    fn div(self, rhs: Self) -> Self {
        let d = rhs.norm_sqr();
        let n = self * Self::new(rhs.re, -rhs.im);
        Self::new(n.re / d, n.im / d)
    }
}

impl Add for FloatExpComplex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for FloatExpComplex {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Mul for FloatExpComplex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Neg for FloatExpComplex {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

/// A complex number with [`BigFloat`] parts (view centers, reference orbits, ground truth).
#[derive(Debug, Clone, PartialEq)]
pub struct BigComplex<B> {
    /// Real part.
    pub re: B,
    /// Imaginary part.
    pub im: B,
}

impl<B: BigFloat> BigComplex<B> {
    /// `re + im·i`.
    #[must_use]
    pub fn new(re: B, im: B) -> Self {
        Self { re, im }
    }

    /// The value 0 with a precision of `bits`.
    #[must_use]
    pub fn zero(bits: u32) -> Self {
        Self::new(B::with_precision(bits), B::with_precision(bits))
    }

    /// Parses two decimal literals, rounded to `bits`.
    ///
    /// # Errors
    /// If either part is not a decimal literal.
    pub fn parse(re: &str, im: &str, bits: u32) -> Result<Self, crate::ParseBigFloatError> {
        Ok(Self::new(B::parse(re, bits)?, B::parse(im, bits)?))
    }

    /// `self + rhs`.
    #[must_use]
    pub fn add(&self, rhs: &Self) -> Self {
        Self::new(self.re.add(&rhs.re), self.im.add(&rhs.im))
    }

    /// `self − rhs`.
    #[must_use]
    pub fn sub(&self, rhs: &Self) -> Self {
        Self::new(self.re.sub(&rhs.re), self.im.sub(&rhs.im))
    }

    /// The exact value of `z` with a precision of `bits` (≥ 53 keeps it exact).
    #[must_use]
    pub fn from_floatexp(z: FloatExpComplex, bits: u32) -> Self {
        Self::new(B::from_floatexp(z.re, bits), B::from_floatexp(z.im, bits))
    }

    /// `self + (re + im·i)` for an `f64` offset (exact: the offset is converted at the
    /// precision of `self`).
    #[must_use]
    pub fn add_f64(&self, re: f64, im: f64) -> Self {
        let bits = self.re.precision();
        Self::new(
            self.re.add(&B::from_f64(re, bits)),
            self.im.add(&B::from_f64(im, bits)),
        )
    }

    /// `self² + c`, the Mandelbrot step, in 3 multiplications (two of them squares).
    #[must_use]
    pub fn sqr_add(&self, c: &Self) -> Self {
        let x2 = self.re.square();
        let y2 = self.im.square();
        let xy = self.re.mul(&self.im);
        Self::new(x2.sub(&y2).add(&c.re), xy.mul_pow2(1).add(&c.im))
    }

    /// The parts as [`FloatExp`].
    #[must_use]
    pub fn to_floatexp(&self) -> FloatExpComplex {
        FloatExpComplex::new(self.re.to_floatexp(), self.im.to_floatexp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Big;

    #[test]
    fn floatexp_complex_matches_f64() {
        let a = FloatExpComplex::from_f64(0.5, -1.25);
        let b = FloatExpComplex::from_f64(-2.0, 0.75);
        assert_eq!(
            (a * b).to_f64(),
            (0.5 * -2.0 - -1.25 * 0.75, 0.5 * 0.75 + -1.25 * -2.0)
        );
        assert_eq!(a.sqr().to_f64(), (0.25 - 1.5625, -1.25));
        assert_eq!((a + b).to_f64(), (-1.5, -0.5));
        assert_eq!((a - b).to_f64(), (2.5, -2.0));
        assert_eq!((-a).to_f64(), (-0.5, 1.25));
        assert_eq!(a.norm_sqr().to_f64(), 0.25 + 1.5625);
        assert_eq!(a.scale(FloatExp::from_f64(4.0)).to_f64(), (2.0, -5.0));
        assert_eq!(a.norm_l1().to_f64(), 1.75);
        let three_four = FloatExpComplex::from_f64(3.0, -4.0);
        assert_eq!(three_four.norm().to_f64(), 5.0);
        let q = ((a * b) / b).to_f64();
        assert!(
            (q.0 - 0.5).abs() < 1e-15 && (q.1 + 1.25).abs() < 1e-15,
            "{q:?}"
        );
    }

    #[test]
    fn f64_complex_ops() {
        let a = F64Complex::new(0.5, -1.25);
        let b = F64Complex::new(-2.0, 0.75);
        assert_eq!(a + b, F64Complex::new(-1.5, -0.5));
        assert_eq!(a * b, F64Complex::new(-1.0 + 0.9375, 0.375 + 2.5));
        assert_eq!(a.norm_sqr(), 0.25 + 1.5625);
        assert_eq!(a.norm_l1(), 1.75);
        assert_eq!(a - b, F64Complex::new(2.5, -2.0));
        let deep = FloatExpComplex::new("1e-400".parse().unwrap(), FloatExp::from_f64(3.0));
        assert_eq!(F64Complex::from(deep), F64Complex::new(0.0, 3.0));
    }

    #[test]
    fn floatexp_complex_deep() {
        // A delta of 1e-1000 squared is 1e-2000: far below f64, exact in FloatExp.
        let d = FloatExpComplex::new("1e-1000".parse().unwrap(), FloatExp::ZERO);
        let s = d.sqr();
        assert!((s.re.log2() + 2000.0 * 10f64.log2()).abs() < 1e-9);
        assert!(s.im.is_zero());
    }

    #[test]
    fn big_step_matches_f64() {
        let c = BigComplex::<Big>::parse("-0.75", "0.1", 128).unwrap();
        let mut z = BigComplex::zero(128);
        let (mut x, mut y) = (0.0_f64, 0.0_f64);
        for _ in 0..20 {
            z = z.sqr_add(&c);
            (x, y) = (x * x - y * y - 0.75, 2.0 * x * y + 0.1);
        }
        let (zr, zi) = z.to_floatexp().to_f64();
        assert!(
            (zr - x).abs() < 1e-12 && (zi - y).abs() < 1e-12,
            "{zr} {zi} vs {x} {y}"
        );
        let tiny = FloatExpComplex::new("1e-500".parse().unwrap(), FloatExp::from_f64(-0.5));
        let back = c.add(&BigComplex::from_floatexp(tiny, 1792)).sub(&c);
        assert_eq!(back.to_floatexp(), tiny);
        let moved = c.add_f64(0.25, -0.1).to_floatexp().to_f64();
        assert!((moved.0 + 0.5).abs() < 1e-15 && moved.1.abs() < 1e-15);
    }
}
