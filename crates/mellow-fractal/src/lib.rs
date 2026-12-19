//! Fractal mathematics on the CPU: reference orbits, period detection and nucleus finding,
//! bilinear-approximation (BLA) tables, and the rayon-parallel CPU iteration kernels that also
//! serve as the reference implementation for the GPU kernels.
//!
//! See `documentation/architecture.md` §3.

pub mod bla;
pub mod escape;
pub mod ground_truth;
pub mod nucleus;
pub mod orbit;
pub mod perturb;

pub use bla::{BLA_PIXEL_SHIFT_LOG2, BlaStep, BlaTable, bla_epsilon};
pub use escape::{
    ESCAPE_RADIUS, ESCAPE_RADIUS_SQ, Escape, escape_time, escape_time_fast, in_cardioid_or_bulb,
    smooth_mu,
};
pub use nucleus::{Cancelled, Nucleus, ball_period, find_nucleus, newton_nucleus, size_estimate};
pub use orbit::{ReferenceOrbit, periodic_reference, reference, reference_resumable};
pub use perturb::{Delta, MixedPerturbation, Perturbation, perturb};
