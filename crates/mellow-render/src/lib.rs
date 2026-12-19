//! Render orchestration: the scene model, backend selection (GPU/CPU), progressive scheduling,
//! caching of reference orbits and raw fields, and cancellation.
//!
//! Phase 1 provides the minimal pipeline: a [`View`] is iterated into a [`Field`] by
//! [`render_cpu`], and [`colorize`] turns the field into RGBA8 pixels.
//!
//! See `documentation/architecture.md` §4.2–4.3.

pub mod color;
pub mod field;
pub mod view;

pub use color::{CosinePalette, colorize};
pub use field::{Field, render_cpu, render_cpu_cancellable};
pub use view::{HOME_CENTER, HOME_HEIGHT, View};
