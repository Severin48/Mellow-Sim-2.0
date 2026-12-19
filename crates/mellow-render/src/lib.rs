//! Render orchestration: the scene model, backend selection (GPU/CPU), progressive scheduling,
//! caching of reference orbits and raw fields, and cancellation.
//!
//! The pipeline so far: a [`View`] (BigFloat center, [`FloatExp`](mellow_math::FloatExp) zoom)
//! is iterated into a [`Field`] by [`render_cpu`] with the [`Tier`] its depth calls for (direct
//! `f64`, or perturbation with BLA around one reference orbit, a nearby nucleus when found and
//! kept across frames in a [`RenderCache`]), and [`colorize`] turns the field into
//! RGBA8 pixels. [`suggest_max_iter`] picks the iteration limit for the next frame from a
//! field's statistics. [`Scene`] files store locations in TOML.
//!
//! See `documentation/architecture.md` §4.2–4.3.

pub mod auto_iter;
pub mod color;
pub mod field;
pub mod reference;
pub mod scene;
pub mod tier;
pub mod view;

pub use auto_iter::{AUTO_MAX_ITER_MAX, AUTO_MAX_ITER_MIN, suggest_max_iter};
pub use color::{CosinePalette, colorize};
pub use field::{
    CYCLE_EPS_PER_PIXEL, DirectKernel, Field, PixelRenderer, RenderOptions, RenderStats,
    render_cpu, render_cpu_cached, render_cpu_cancellable, render_pixels,
};
pub use reference::{Preparation, Reference, ReferenceMode, RenderCache};
pub use scene::{MAX_SIDE, MaxIter, Scene, SceneError, format_big, tidy_decimal};
pub use tier::{DIRECT_MIN_SPACING, F64_DELTA_MIN_SPACING, Tier};
pub use view::{HOME_CENTER, HOME_HEIGHT, View};
