# Mellow Sim 2.0: Architecture

> Status: **draft**, 2026-12-19 (Phase 0 findings added the same day). Each decision is marked **Decided** or **Proposed**.
> Proposed items are confirmed or revised by benchmarks during implementation.

## 1. Goals and non-goals

**Goals**

1. Interactive deep-zoom GUI that stays responsive at any depth (target: 1e-1000 and
   deeper), with progressive refinement instead of blocking renders.
2. State-of-the-art deep-zoom math: perturbation, rebasing, bilinear approximation (BLA),
   extended-range floats, and automatic reference and nucleus finding.
3. GPU acceleration on NVIDIA **and** AMD from one code path, plus a parallel CPU path that
   also serves as the reference implementation.
4. Good-looking output: modern coloring, lighting and post-processing, adjustable live
   without recomputing the fractal.
5. Export of screenshots (PNG 8/16-bit, EXR raw data) and zoom videos (hardware or
   software encoding).
6. **Simple setup:** `cargo build` is the only build step. No submodules, no CMake, and no
   native libraries to install. ffmpeg is a runtime dependency, needed only for video.

**Non-goals for now** (the design leaves room for them):

- Other formulas (Burning Ship, Multibrot, hybrids). Formulas sit behind a trait.
- Web/WASM build. wgpu makes this possible later.
- 3D fractals.

## 2. Technology stack

| Concern | Choice | Status |
|---|---|---|
| Core language | **Rust** (stable, MSVC toolchain on Windows) | Decided |
| GPU compute | **wgpu** with **WGSL** shaders (Vulkan / DX12 / Metal). Version pinned to the one eframe uses (currently wgpu 30 / eframe 0.38), so the GUI and renderer share one device | Decided |
| CPU parallelism | **rayon** (work-stealing over tiles); SIMD later (`wide` or `std::simd` when stable) | Decided |
| GUI | **egui / eframe** with the wgpu backend, sharing the renderer's device | Decided |
| Arbitrary precision | Pure-Rust implementation behind a `BigFloat` trait; `rug` (GMP/MPFR) as an optional feature | Proposed (benchmark) |
| Image I/O | `image` (PNG 8/16-bit), `exr` (OpenEXR raw fields) | Decided |
| Video encoding | **ffmpeg as a subprocess**, raw frames piped to stdin | Decided |
| Scene/location files | TOML via `serde`; coordinates stored as decimal strings | Proposed |
| Benchmarks | `criterion` | Decided |
| Python | **Optional** tooling in `tools/` (uv-managed): ground truth via mpmath, plots, palette design | Decided |

### 2.1 Why Rust: evaluation

| Criterion | Rust | C++ (old version) | Python |
|---|---|---|---|
| Raw CPU performance | Same as C++ (LLVM) | Excellent | Only via numba/C extensions |
| Vendor-neutral GPU | wgpu: Vulkan/DX12/Metal, NVIDIA + AMD + Intel | OpenCL (stagnant) or CUDA (NVIDIA only) / HIP | cupy (CUDA), taichi; heavy dependencies |
| Build/setup on Windows | `cargo build`, done | CMake/vcxproj + vcpkg/submodules | Easy, but the fast paths add big dependencies |
| Arbitrary precision | Pure-Rust crates (slower than MPFR); `rug` needs GNU toolchain on Windows | MPFR/GMP (best), but painful on Windows | mpmath/gmpy2 (fine for tools, slow in loops) |
| GUI | egui (immediate mode, integrates with wgpu) | Dear ImGui / Qt | PySide/DearPyGui (GIL limits responsiveness) |
| Correctness of parallel code | Data-race freedom enforced by the compiler | Manual | GIL |

**Verdict: Rust.** It matches C++ speed, gives vendor-neutral GPU compute through wgpu, makes
setup trivial with cargo, and prevents data races at compile time, which matters for a renderer
with a GUI thread, worker threads and GPU queues.

**Known risks and mitigations**

1. *Arbitrary precision is weaker than MPFR in pure Rust.* High precision is only needed for
   the **reference orbit**: one orbit per view, which is reused while zooming into the same
   area. Its cost is O(iterations × limbs²) and it runs on a background thread. Mitigations:
   the `BigFloat` trait, a benchmark of the candidates (`dashu-float`, `astro-float`; a custom
   fixed-point limb type if neither suffices), and `rug` behind a cargo feature for users with a
   GNU toolchain. Outcome in §3.1 (D9).
2. *WGSL has no portable f64.* This is irrelevant to the design: consumer GPUs run FP64 at 1/32
   to 1/64 of FP32 speed (including the RTX 50 series), so GPU deep zoom uses **f32 and
   extended-exponent f32** anyway (see §3.1).
3. *GPU debugging tools are less mature than CUDA's.* Every GPU kernel has a CPU twin in
   `mellow-fractal`, and tests compare them.
4. *Compile times.* The code is split into a workspace, and dependencies are optimized in dev
   builds (`[profile.dev.package."*"] opt-level = 3`).

### 2.2 Platforms

| Machine | Role |
|---|---|
| Windows 11, RTX 5070 Ti, Ryzen 9 5950X | Primary development and rendering. Uses the **Vulkan** backend (see below). |
| MacBook Pro (Apple M5) | Second platform through wgpu's Metal backend. Apple GPUs have **no f64 at all**, which confirms the f32/FloatExp GPU design. A useful check that nothing depends on NVIDIA. |
| WSL (Linux) | Linux build and CPU-only tests. GPU access inside WSL goes through translation layers and is not a target. |

**Backend choice (measured with `mellow gpu`, wgpu 30, RTX 5070 Ti):** only the Vulkan backend
exposes `SHADER_F64`, `SHADER_F16` and `SUBGROUP`. DX12 and GL expose none of them. The adapter
ranking in `mellow-gpu` therefore prefers discrete GPU → Vulkan/Metal → DX12 → GL, and the GUI and
CLI share that ranking. `WGPU_BACKEND=dx12` can still force another backend.

**Buffer limits:** the maximum storage-buffer *binding* is 2 GiB (the maximum buffer is 4 GiB),
even with 16 GB of VRAM. See §3.5 for the consequences.

### 2.3 Why only Rust, WGSL and optional Python

One language for the whole pipeline keeps setup
simple. The only other languages are **WGSL** (shaders; it has to be a shading language) and
optional **Python** for offline tooling (high-precision ground truth with mpmath, benchmark
plots, palette experiments). Python is never needed to build or run the application.

## 3. Mathematical approach

### 3.1 Precision tiers

The renderer picks a tier from the zoom depth. Approximate thresholds:

| Pixel spacing | Method | Delta / pixel number type | Backend |
|---|---|---|---|
| > 1e-7 | Direct iteration | f32 (GPU) / f64 (CPU) | GPU, CPU |
| ~1e-6 … ~1e-30 | Perturbation | f32 deltas | GPU |
| 1e-7 … 1e-290 | Perturbation | f64 deltas | CPU |
| any deeper | Perturbation | **FloatExp** (f32 or f64 mantissa + i32 exponent) | GPU, CPU |

The CPU thresholds are `DIRECT_MIN_SPACING` and `F64_DELTA_MIN_SPACING` in
`mellow-render/src/tier.rs` (D14). Direct `f64` rounds relative to `|z|`, about
`2⁻⁵³/spacing` pixels per step, and its error against ground truth grows about 10× per decade
of zoom: worst `|Δμ|` 4e-3 at spacing 4e-8, 0.024 at 4e-9 (seahorse point, P2.3 `tier_survey`),
so it stops at 1e-7 with a 5× margin. Perturbation rounds relative to `δz` and stays below
`|Δμ|` 1e-5 at every depth tested.

- **FloatExp** (extended range): a mantissa plus a separate integer exponent, normalized
  lazily. It lifts the f32 limit of 1e-38 and the f64 limit of 1e-308. Because BLA skips most
  iterations at depth, FloatExp's per-step overhead matters little in practice. On the CPU a
  FloatExp pixel also runs plain **f64 steps** while `|δz|` is far inside the f64 range and
  `|δc|` is negligible next to it (`MixedPerturbation`: `|δz|_1 > max(2⁻⁵⁰⁰, 2⁶⁰·|δc|_1)`),
  and switches back to FloatExp when a rebase makes `|δz|` tiny again. With BLA this took c = i
  at 1e-300 from 32.7 s (P2.3) to 0.44 s at 1280×720.
- The **view center** is stored as `BigFloat` (precision grows with depth: about
  `log2(1/pixel_spacing) + 64` bits). **Zoom** is stored as FloatExp.
- Iteration counts at depth reach 1e6 to 1e9, beyond the 24-bit f32 mantissa. The integer
  iteration count is therefore stored as `u32`/`u64`, with the fractional part as f32.
- Derivatives (for distance estimation) overflow f32 at depth, so they use FloatExp or a
  per-pixel log scale.

**Number types (`mellow-math`).** `FloatExp { m: f64, e: i32 }` keeps `1 ≤ |m| < 2` after
every operation (normalizing is a bit extraction, so it is done eagerly, not lazily); its range
is about 10^±646 million. `BigFloat` is a small trait (add, sub, mul, square, mul by an integer
or a power of 2, compare, decimal parse/print, conversion to f64/FloatExp), implemented for both
candidates; results take the larger operand precision, rounded to nearest even.
Precision for a view: `log2(1/spacing) + 64` bits, rounded up to a multiple of 64
(`precision_for_spacing`).

**BigFloat backend (D9).** Benchmark `cargo bench -p mellow-math --bench bigfloat` (Ryzen 9
5950X, 2026-12-19): one complex step `z ← z² + c` (2 squares + 1 mul), µs per step, and parsing
a 1000-digit decimal at 3392 bits:

| Bits | 128 | 512 | 1024 | 2048 | 3392 | 4096 | parse 1000 digits |
|---|---|---|---|---|---|---|---|
| `astro-float` 0.9 | **0.49** | **0.75** | **1.31** | 3.26 | 6.87 | 9.39 | **58 µs** |
| `dashu-float` 0.6 | 1.36 | 1.70 | 1.97 | **3.02** | **4.74** | **6.39** | 9.3 ms |

`astro-float` is the default (`pub type Big = AstroFloat`): 1.5–2.8× faster up to 1024 bits
(depth ~1e-290, the range of most zooms) and 160× faster at parsing. `dashu-float` wins above
about 2048 bits (1.45× at 3392 bits, depth 1e-1000), probably through Karatsuba; it stays
compiled as the alternative for very deep orbits and as a cross-check (tests require both
backends to give identical orbits and ground truth). Both crates spend most of the time at low
precision on allocation and normalization (a 128-bit step does about 10 ns of arithmetic). A
custom fixed-point type with in-place `sqr_add` would close that gap, but the orbit is one per
view and not the bottleneck there, so it is not written. **Settled in P2.4:** reference orbits
take 1000 steps in 1.5 ms (astro) / 2.2 ms (dashu) at 1152 bits (1e-300) and 7.3 / 5.1 ms at
3520 bits (1e-1000) (`cargo bench -p mellow-fractal --bench perturb`), so a 5000-step reference
at 1e-1000 (with nucleus search) costs ~150 ms against seconds of pixels. Neither a
precision-dependent backend nor a fixed-point type is worth it while pixels run on one CPU
thread; revisit once the GPU makes pixels cheap (Phase 3). Ground truth (`mellow_fractal::ground_truth`) iterates 1e5 steps at 4096
bits in 0.95 s for a full-mantissa point (0.16 s for c = i, whose iterates are short).

### 3.2 Perturbation

Compute one high-precision **reference orbit** `Z_n` at the reference point `C`. Each pixel
`c = C + δc` then iterates only its small deviation `δz_n = z_n − Z_n` in low precision:

```
δz_{n+1} = 2·Z_n·δz_n + δz_n² + δc
```

`Z_n` is rounded and stored in low precision (f32/f64, or FloatExp where needed) and uploaded
to the GPU once per reference.

**CPU implementation (P2.3).** `mellow_fractal::orbit::reference` iterates the view center at
view precision and stores `Z_0 … Z_N` as both `F64Complex` and `FloatExpComplex` (N = escape
index or `max_iter`). `mellow_fractal::perturb` is one generic loop over a small `Delta` trait
(`F64Complex`, `FloatExpComplex`), computing `(2·Z + δz)·δz + δc` per step. Pixels get
`δc = offset · spacing` from `View::pixel_delta`, never a BigFloat pixel coordinate.

**P2.4.** `Perturbation { reference, bla, interior }` adds BLA steps (§3.4), a periodic
reference that runs cyclically (§3.5) and interior checks (§3.6). The reference comes from
`mellow_render::RenderCache` (§3.5), which keeps it across frames.

**Accuracy.** Rounding in the loop acts like a shift of `c` by about `n · 2⁻⁵³ · d` pixels
(`n` iterations, `d` pixels from the reference). That is invisible except for pixels whose
orbit wanders chaotically for hundreds of iterations after leaving the reference; their μ is
noise at the pixel scale (see the stability criterion in §8).

### 3.3 Rebasing (Zhuoran, 2021)

Older approaches (Pauldelbrot's glitch criterion plus multiple references) detected and
re-rendered "glitched" pixels. **Rebasing** avoids glitches with a single reference:

```
if |Z_n + δz_n| < |δz_n|:      # the pixel orbit is closer to 0 than to the reference
    δz := Z_n + δz_n;  n := 0  # restart from the start of the reference orbit
```

The same move is applied when the pixel reaches the end of a reference orbit that escaped.
This removes glitch detection and multi-reference bookkeeping.

In `perturb` the test runs after the escape test of each step, and also at the last stored
iterate of a bounded reference (`max_iter` reached), so a pixel can outlive its reference. The
global iteration count keeps running; only the reference index restarts.

### 3.4 Bilinear approximation (BLA)

For `l` consecutive steps starting at reference index `m`, as long as `|δz|` stays below a
validity radius `r`:

```
δz_{m+l} ≈ A·δz_m + B·δc
```

- Single step: `A = 2·Z_m`, `B = 1`, valid while `|δz| < r ≈ ε·|Z_m|`. Here `ε` comes from
  the precision of the number type (≈2⁻²⁴ for f32, ≈2⁻⁵³ for f64).
- Merging step `x` followed by `y`: `A = A_y·A_x`, `B = A_y·B_x + B_y`,
  `r = min(r_x, max(0, (r_y − |B_x|·|δc|_max) / |A_x|))`.
- Steps are merged pairwise into a **binary table** (levels of length 1, 2, 4, …). Each pixel
  greedily takes the longest valid step. This skips the vast majority of iterations at deep
  zooms; skips of millions of iterations are common inside minibrot areas.
- BLA **supersedes series approximation** (K.I. Martin 2013). Series approximation is not
  implemented except possibly as a benchmark comparison.
- The exact constants (ε, safety factors) are tuned against ground truth in tests.

**Implementation (P2.4, `mellow_fractal::bla`).** Levels of length 2, 4, 8, … (single steps
are not stored, `BLA_MIN_LEVEL = 1`: a plain step costs as much as applying one); level `k`
entry `j` starts at reference index `1 + j·2^(k+1)`. Entries are built and merged in FloatExp,
then stored as `BlaStep<D>` for the delta type (an f64 entry whose `A`/`B` would overflow gets
`r = 0`). Validity is tested as `|re| + |im| < r` (L1 norm, no squares to underflow). Radii
never grow with the level at the same `m`, so the lookup climbs from the shortest step and stops
at the first that fails.

- **ε is pixel-relative, not the type's precision** (D15): `ε = 2⁻³⁰ · spacing / |δc|_max`
  (`bla_epsilon`). Dropping `δz²` where `|δz| = ε·|Z|` shifts a pixel by about `ε·d` pixels
  (`d` = distance from the reference in pixels), so this bounds the shift at 2⁻³⁰ px per
  binding step at any image size. Worst `|Δμ|` over the test scenes (1e-30 seahorse, 65000
  iterations): 2⁻²⁶ px 0.014 (fails), 2⁻²⁸ 0.0027, 2⁻³⁰ 0.00063. A fixed ε = 2⁻⁵³ never applied
  at shallow depth, 2⁻²⁴ failed at 1e-12, and 2⁻³⁶ was needed at 1280×720.
- Build time: 100k reference steps in 12 ms (f64 and FloatExp tables). Pixel rates
  (criterion, 64 pixels): f64 deltas at P 1e-30 310 M → 1650 M iterations/s with BLA,
  FloatExp at c = i 1e-300 21 M → 259 M/s. At shallow perturbation depths (1e-7…1e-12) BLA
  rarely applies and the failed lookups cost 5–10%; a back-off after failed lookups was tried
  and made deep views 2.6× slower (they need lookups right after each rebase), so it was
  dropped.

### 3.5 Reference selection and nucleus finding

- Default reference: the view center.
- Better reference: a nearby **periodic nucleus** (minibrot center). Find the period with
  ball or box period detection, then refine the nucleus with **Newton's method** in
  `BigFloat`. A periodic reference never escapes and can be iterated indefinitely. The same
  machinery powers "auto-zoom into the nearest minibrot" for exploration and video paths.
- **Reuse:** while the view zooms in around the same point, the reference and BLA table stay
  valid. Only `δc` changes, and the BLA table is rebuilt when `|δc|_max` changes a lot. A
  higher max-iteration count only *extends* the orbit.

**Implementation (P2.4, D16).** `mellow_fractal::nucleus`: `ball_period` iterates the view
center with a ball of the view's half-diagonal (`r ← (2|z| + r)·r + radius`) and returns the
first `n` where the ball contains 0; `newton_nucleus` refines `c` for `z_p(c) = 0` in BigFloat
(derivative and step in FloatExp, ≤ 64 steps, tolerance `2^(16 − bits)`); `size_estimate` gives
the minibrot's size from the periodic orbit (`1/(β·λ²)`). `periodic_reference` iterates P − 1
steps and stores an exact `Z_P = 0`; the pixel loop's rebase at the last index (`m == last`,
§3.3) then wraps it around, so no special code is needed. CLI: `mellow nucleus` prints
period, coordinates and size and can save a scene around the minibrot.

`mellow_render::RenderCache::prepare` (CLI and GUI worker): in `auto` mode (default; `center`
is the alternative) a nucleus found within 1 half-diagonal of the view center becomes the
reference, else the center (with `search_limit = max_iter`: a higher limit searches again).
Precision is the view's + 64 bits (`REFERENCE_EXTRA_BITS`), so the reference survives zooming
in. It is reused while the precision suffices, the view center lies within 2 half-diagonals of
it, the mode matches, and the period search would not change; a bounded center orbit is
*extended* when `max_iter` grows. BLA tables are rebuilt when `|δc|_max` grows at all or
shrinks more than 16× (`BLA_REBUILD_RATIO`). Reference and nucleus search poll the
cancellation flag.
- **Memory:** 1e9 reference steps × 8 B (complex f32) = 8 GB. A VRAM budget caps the orbit
  length. A single storage binding holds at most 2 GiB (≈268M complex-f32 steps), so long orbits
  (and BLA tables) are split into segments across several bindings or uploaded as a moving
  window. Later, compress the reference orbit (store sparse waypoints and regenerate segments
  on demand).

### 3.6 Per-pixel quantities

- **Escape** with a large radius (e.g. 2¹⁰) for an accurate **smooth iteration count**:
  `μ = n + 1 − log₂(ln|z|)`.
- **Derivative** `dz/dc` (`d_{n+1} = 2·z_n·d_n + 1`, using the full `z_n = Z_n + δz_n`) gives
  the **exterior distance estimate** `DE = |z|·ln|z| / |d|` and the **surface normal**
  `u = z/d` for slope lighting.
- **Interior detection:** the derivative with respect to `z` (`|dz/dz| < ε`) indicates an
  attracting cycle and enables early exit plus interior coloring. Brent cycle detection is
  used on the shallow direct path, together with the main-cardioid and period-2-bulb tests.
  Its tolerance is relative to the pixel spacing (1e-4 × spacing): 1e-2 × spacing already
  misjudged slowly escaping pixels near parabolic points. The checked path gives byte-identical
  images to the plain loop on the baseline views.
- **Interior checks in perturbation (P2.4, D17).** Brent on the joint state `(m, δz)` after
  step and rebase: a pixel is proven interior when it returns to the saved reference index with
  `δz` within 2⁻¹⁰·|δz| of the saved value (`CYCLE_REL_LOG2`) **and** the product of the step
  derivatives since the save satisfies `|∂z/∂z_saved|² < 2⁻²⁰` (`CYCLE_MAX_DERIVATIVE_SQ`, a
  strongly attracting cycle). The tolerance cannot be tight: rebase cancellation leaves noise
  of ~2⁻¹⁸·|δz|. A tolerance relative to `|z|` gave false positives (a period-797 minibrot at
  1e-598 was "100% proven", 88.6% actually escape). The derivative is an f64 product folded
  into a FloatExp scale when it leaves 2^±200 (deep minis multiply factors of 10^±1000,
  `∞·0 = NaN` otherwise). Cost: 10–20% on views without interior, up to 2× on BLA-heavy
  minibrot views where the check runs between long BLA steps; deep minibrot interiors still
  prove slowly (one Brent window per period). Adaptive checks are a follow-up.
- **Accumulators for coloring:** stripe average (Härkönen), triangle inequality average,
  orbit traps, final angle `arg(z)`.
- **Automatic max iterations** from the iteration histogram of the previous frame
  (`mellow_render::suggest_max_iter`): double while >0.5% of the non-proven pixels hit the limit
  and >0.2% escape in the upper half of the range; lower to 4× the 99.9th escape percentile when
  that percentile is below 1/8 of the limit; clamp to 256..=1e8. The gap between the two rules
  keeps the value from oscillating.

## 4. System architecture

### 4.1 Workspace layout

```
mellow-sim-2.0/
├─ Cargo.toml               workspace root
├─ crates/
│  ├─ mellow-math/          BigFloat trait + impls, FloatExp, complex types, coordinates
│  ├─ mellow-fractal/       reference orbits, nucleus/period finding, BLA tables,
│  │                        CPU kernels (rayon), Formula trait
│  ├─ mellow-gpu/           wgpu device, buffers, compute pipelines (iterate, color, post),
│  │                        WGSL in src/shaders/*.wgsl
│  ├─ mellow-render/        Scene model, renderer facade (backend choice), progressive
│  │                        scheduler, caches, cancellation
│  └─ mellow-export/        PNG/EXR writers, ffmpeg pipe, video pipelines
├─ apps/
│  ├─ mellow-gui/           eframe application
│  └─ mellow-cli/           headless renders of stills and videos from scene files
├─ scenes/                  example + regression locations (*.toml)
├─ tools/                   optional Python (uv): ground truth, plots, palette design
├─ documentation/           tracked docs (this file)
└─ docs/plans/              local plans (gitignored)
```

Dependency direction: `apps → render → {gpu, fractal, export} → math`. `mellow-fractal` has no
GPU dependency, so it can be tested in isolation.

### 4.2 Render pipeline

```
Scene  (center: BigFloat, zoom: FloatExp, rotation, formula, max_iter, color + FX params)
  │
  ▼
[1] Reference stage     CPU, high precision, background thread, cancellable
    nucleus search → reference orbit Z_n → BLA table       (cached, reused across frames)
  │
  ▼
[2] Iteration stage     GPU compute (or CPU rayon tiles)
    perturbation + rebasing + BLA skipping  →  RAW FIELD (per-pixel G-buffer)
    progressive: low-res preview → full res → extra AA samples accumulate
  │
  ▼
[3] Coloring stage      GPU: raw field + palette + lighting  →  linear HDR color (rgba16f)
  │
  ▼
[4] Post stage          GPU: AA resolve, bloom, tone map, grading, dither  →  sRGB
  │
  ▼
GUI texture  |  PNG  |  EXR  |  ffmpeg pipe
```

The key design property: **stages 3–4 are cheap and separate from stage 2.** Palette,
lighting and effects can be changed live at full frame rate without re-iterating, and exported
raw fields can be recolored later, including whole videos.

**Raw field layout** (struct-of-arrays GPU storage buffers, exportable as EXR channels):
iteration count (u32) and fraction (f32), log of the distance estimate (f32), normal (2× f16),
stripe/TIA accumulators (f32), and flags (interior, period, escaped).

### 4.3 Threading and scheduling

- **GUI thread** (eframe) never blocks. It sends `RenderRequest`s and shows the latest
  available texture.
- **Render coordinator thread** owns the job queue. Each new view increments a *generation*
  counter, and stale work is cancelled cooperatively.
- **Reference worker(s)** compute orbits and BLA tables in the background. A deeper or extended
  orbit can be computed while the current one is still in use.
- **GPU work is chunked:** each dispatch has a bounded iteration budget, and per-pixel state
  (`n`, `δz`, derivative) is persisted between dispatches. This keeps frames interactive and
  avoids the Windows GPU watchdog (TDR, about 2 s). The old version's `continue_mandel` kernel
  was a first form of this.
- **CPU backend:** 64×64 tiles in a `rayon` pool, with tiles ordered center-out so the region
  of interest finishes first.
- **Instant feedback while navigating:** the previous frame is reprojected (scaled/panned) as a
  placeholder while the new one refines.

### 4.4 Interaction (GUI)

Scroll-zoom around the cursor, drag to pan, zoom box, rotation, undo/redo history, location
bookmarks (scene files), a live palette/effects panel, an info overlay (depth, iterations,
reference period, timings, backend), "zoom to nearest minibrot", and screenshot/video export
dialogs.

## 5. Coloring and after-effects

**Coloring**
- Smooth iteration with cyclic palettes. Iteration is log-scaled so the palette density
  stays constant across depth. Optional histogram equalization. Until Phase 4, `colorize`
  measures μ from the field's smallest escaped μ: deep views have μ in the thousands but vary
  by only tens across the image, which `ln(1 + μ)` alone squeezes into a flat color.
- Palettes are gradients interpolated in **OKLab/OKLCH**, which avoids muddy RGB midpoints. A
  gradient editor and palette offset animation are included.
- **Distance estimation** for crisp filaments and boundary glow.
- **Slope / normal-map lighting** (Lambert and Blinn-Phong, multiple lights, adjustable height).
- **Stripe average** and **triangle inequality average** coloring, orbit traps, interior coloring.
- Layers blend several of these, for example palette × lighting + DE glow.

**Post-processing** (GPU, linear HDR until the final step)
- Supersampling: jittered samples (blue-noise or Halton) with a Gaussian or Lanczos
  reconstruction filter. It refines progressively while the view is idle.
- Bloom (mip-chain or dual-Kawase), tone mapping (AgX or ACES), exposure, contrast,
  saturation, curves.
- Vignette, optional film grain, and optional subtle chromatic aberration.
- **Blue-noise dithering** on output, which removes banding in 8-bit images and video.

## 6. Export

### 6.1 Stills
PNG 8/16-bit at any resolution (tiled rendering for images larger than a GPU texture) and EXR
with the raw field for later recoloring. Scene metadata is embedded in the PNG text chunks, so
a screenshot can be reopened as a location.

### 6.2 Video: two modes
- **Keyframe mode** (zoomasm-style, the default for straight zooms): render oversized keyframes
  at zoom factors 2ᵏ and store their raw fields on disk. Each output frame blends the two
  enclosing keyframes, scaled and optionally rotated. Cost: about `log₂(total zoom)` keyframes
  instead of `fps × duration` full renders. The whole video can be recolored without
  recomputing.
- **Direct mode:** render every frame. Use it for arbitrary camera paths, pans and true motion
  blur (sub-frame accumulation). The reference orbit is shared across frames.
- **Pacing:** constant speed in log-zoom space, optional ease-in/out, and an iteration ramp.
- **Encoding:** frames are piped to ffmpeg. Presets: `hevc_nvenc`/`av1_nvenc`, `*_amf` (AMD),
  `libx265` (quality), ProRes or a PNG sequence (editing). Output is 10-bit to avoid banding.
- **Resumable:** keyframes and frames are cached on disk, so a crash does not lose hours of
  rendering.

## 7. Data formats

- **Scene file (TOML, D10):** `center_re`/`center_im` as decimal strings in full precision,
  `zoom` as a string (magnification, e.g. `"3.2e1234"` for a visible height of about
  1e-1234), `width`/`height`, `max_iter` (a count or `"auto"`), `palette` (a name), and free-text
  `description`/`source`. Unknown keys are rejected. Later: rotation, formula, effect stack.
  `mellow_render::Scene` (`load`/`save`/`from_toml`/`to_toml`); test locations live in
  `scenes/test/`, named by depth and purpose.
- **Palettes:** TOML gradient definitions in `scenes/palettes/`.
- **Raw fields:** multi-channel EXR.
- **Import:** Kalles Fraktaler `.kfr` locations (nice-to-have; gives access to many known deep
  locations).

## 8. Verification and performance

- **Ground truth:** a slow, direct `BigFloat` iteration of sample pixels is compared with the
  perturbation/BLA results (iteration counts equal on almost all pixels, within a tolerance).
  Optional mpmath scripts in `tools/` generate independent reference data.
  `mellow_fractal::ground_truth` holds the criteria: ≥ 99.5% of *stable* samples agree in class
  and iteration count ±1, `|Δμ|` < 0.01, at most 10% unstable. A sample is unstable when
  shifting its point by 2⁻²⁰ pixel moves its ground truth beyond those limits (μ varies by more
  than ~1e4 per pixel: chaotic orbits that no 53-bit method reproduces). Glitches spoil smooth,
  stable regions, so they are still caught. `crates/mellow-render/tests/scenes_ground_truth.rs`
  checks every `scenes/test` scene at full size (145 samples each) with every tier that
  applies.
- **Backend equivalence:** GPU output is compared with CPU output on the same scenes.
- **Golden images:** small renders of `scenes/test/*` with a tolerant image diff.
- **Benchmarks (criterion):** reference orbit speed per precision, BLA table build,
  pixel-iterations per second per tier and backend. Results are tracked across changes.
  Benches: `mellow-math --bench bigfloat`, `mellow-fractal --bench escape` and `--bench
  perturb`; the full-size table per phase is in `docs/plans/checklist.md`.
- **Hard locations:** a curated set of deep, dense and glitch-prone locations.

## 9. Decision log

| # | Decision | Status |
|---|---|---|
| D1 | Rust for all application code | Decided |
| D2 | wgpu + WGSL for GPU (no CUDA/OpenCL) | Decided |
| D3 | egui/eframe GUI sharing the wgpu device | Decided |
| D4 | f32/FloatExp on the GPU; no reliance on GPU f64 | Decided |
| D5 | Rebasing + BLA (no glitch detection, no series approximation) | Decided |
| D6 | Compute (raw field) separated from coloring/post | Decided |
| D7 | ffmpeg as a subprocess, not linked | Decided |
| D8 | Python only for optional offline tooling | Decided |
| D9 | Arbitrary-precision backend: `astro-float` by default (`Big`); `dashu-float` kept for > 2048 bits and as a cross-check; no custom fixed-point for now (§3.1) | Decided (P2.2) |
| D10 | TOML scene files: decimal-string center and zoom, size, max_iter (count or `auto`), palette name, notes (§7) | Decided (P2.3) |
| D11 | Prefer Vulkan (Windows/Linux) and Metal (macOS); shared adapter ranking for GUI and CLI | Decided |
| D12 | wgpu version follows eframe's; bump both together | Decided |
| D13 | GUI renders on a worker thread: newest request wins (generation counter), stale renders cancel cooperatively (per-pixel poll), the old frame is reprojected as a placeholder | Decided (Phase 1) |
| D14 | CPU tiers by pixel spacing: direct f64 above 1e-7 (measured against ground truth, not the planned 1e-12), f64-delta perturbation above 1e-290, FloatExp below; one reference at the view center, rebasing, no glitch detection (§3.1–3.3) | Decided (P2.3) |
| D15 | BLA ε relative to the pixel: `2⁻³⁰·spacing/|δc|_max` (a pixel shift bound), not the delta type's precision; levels from length 2; L1 validity test (§3.4) | Decided (P2.4) |
| D16 | Reference: periodic nucleus (ball period + BigFloat Newton) within one half-diagonal, else the center; view precision + 64 bits; reused across frames (offset ≤ 2 half-diagonals, orbit extended, BLA rebuilt on 16× `|δc|_max` change); FloatExp pixels take f64 steps when safe; no precision-dependent backend or fixed-point (§3.1, §3.5) | Decided (P2.4) |
| D17 | Perturbation interior check: Brent on `(m, δz)`, loose repeat tolerance 2⁻¹⁰·|δz| plus derivative gate `|∂z/∂z_saved|² < 2⁻²⁰` (§3.6) | Decided (P2.4) |

## 10. Open questions

- f16 versus f32 for raw-field channels (memory versus quality at 8K+).
- How to generalize BLA for non-analytic formulas (e.g. Burning Ship needs special handling)
  once other formulas are added.
- CI: GitHub Actions for fmt/clippy/CPU tests on Windows, Linux and macOS once a remote exists.
  GPU tests stay local, on the RTX 5070 Ti and the M5.

## 11. References

- K. I. Martin, *SuperFractalThing Maths* (2013): perturbation and series approximation.
- Pauldelbrot, glitch detection criterion (fractalforums, 2014).
- Zhuoran, rebasing and bilinear approximation (fractalforums.org, 2021); the *Imagina* renderer.
- Claude Heiland-Allen (mathr.co.uk): *Deep zoom theory and practice*; Kalles Fraktaler 2+,
  Fraktaler 3, and *zoomasm* (keyframe video assembly).
- M. Renzetti, *FractalShark*: CUDA perturbation with linear approximation and HDR floats.
- J. Härkönen, *On Smooth Fractal Coloring Techniques* (2007): stripe average coloring.
- B. Ottosson, *A perceptual color space for image processing* (OKLab, 2020).
- I. Quilez: articles on smooth iteration count and distance estimation.
