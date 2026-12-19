//! Fractal mathematics on the CPU: reference orbits, period detection and nucleus finding,
//! bilinear-approximation (BLA) tables, and the rayon-parallel CPU iteration kernels that also
//! serve as the reference implementation for the GPU kernels.
//!
//! See `documentation/architecture.md` §3.

pub mod escape;
pub mod ground_truth;
pub mod orbit;
pub mod perturb;

pub use escape::{
    ESCAPE_RADIUS, ESCAPE_RADIUS_SQ, Escape, escape_time, escape_time_fast, in_cardioid_or_bulb,
    smooth_mu,
};
pub use orbit::{ReferenceOrbit, reference};
pub use perturb::{Delta, perturb};
