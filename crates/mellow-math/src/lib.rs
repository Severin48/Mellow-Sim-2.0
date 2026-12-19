//! Numeric foundations: arbitrary-precision `BigFloat` (trait + implementations),
//! extended-range `FloatExp`, complex number types and view coordinates.
//!
//! See `documentation/architecture.md` §3.1.

pub mod bigfloat;
pub mod complex;
pub mod floatexp;

pub use bigfloat::{
    AstroFloat, Big, BigFloat, DashuFloat, GUARD_BITS, ParseBigFloatError, precision_for_spacing,
};
pub use complex::{BigComplex, F64Complex, FloatExpComplex};
pub use floatexp::{FloatExp, ParseFloatExpError};
