# Mellow Sim 2.0

A fast, beautiful, deep-zooming Mandelbrot explorer, the successor to the original
C++/OpenCL MellowSim.

- **Unlimited zoom depth**: perturbation theory with rebasing, bilinear approximation (BLA),
  and extended-exponent floats.
- **GPU and CPU**: vendor-neutral GPU compute through wgpu (Vulkan/DX12/Metal, so NVIDIA and AMD
  both work) plus a rayon-parallel CPU path.
- **Good-looking output**: distance estimation, slope lighting, stripe coloring, OKLab palettes,
  bloom, tone mapping and supersampling.
- **Export**: PNG and EXR stills, and zoom videos through ffmpeg (NVENC, AMF, x265, ProRes).

Status: Phase 1 (first light) done: the GUI shows and navigates the set (single-threaded
direct f64, usable to a zoom of about 1e13), and the CLI writes PNGs. Phase 2 (math
performance) is next. See [documentation/architecture.md](documentation/architecture.md).

## Requirements

- Rust (stable, installed via [rustup](https://rustup.rs)). On Windows the MSVC toolchain is used.
- ffmpeg on `PATH`, needed only for video export.
- Optional: [uv](https://docs.astral.sh/uv/) for the Python scripts in `tools/`.

## Build and run

```sh
cargo build --release
cargo run --release -p mellow-gui        # interactive explorer
cargo run --release -p mellow-gui -- scenes/test/misiurewicz-i-1e-300.toml  # open a scene
cargo run --release -p mellow-cli -- gpu # list GPU adapters and the one the renderer uses
cargo run --release -p mellow-cli -- render --center=-0.75,0 --zoom 1 --size 1280x720 \
    --max-iter 1000 -o output/render.png  # still image (these are the defaults)
cargo run --release -p mellow-cli -- render --scene scenes/test/misiurewicz-i-1e-1000.toml \
    -o output/deep.png                    # a scene file (flags override its values)
# --max-iter auto picks the limit from preview renders; --plain disables the interior checks;
# --tier direct|f64|floatexp forces an iteration method; --save-scene FILE writes the scene
# Center and zoom take decimals of any length and depth, e.g. --zoom 1e1000.
cargo bench -p mellow-fractal --bench escape  # criterion benchmarks of the per-pixel cost
```

Before committing, run `cargo fmt --all`, `cargo clippy --workspace --all-targets` and
`cargo test --workspace`.

The renderer prefers the Vulkan backend (Metal on macOS), because on Windows only Vulkan
exposes the shader features it uses. Set `WGPU_BACKEND=dx12` (or `vulkan`, `metal`, `gl`) to
override it, and `RUST_LOG=debug` for verbose logs.

## Repository layout

| Path             | Contents                                              |
|------------------|-------------------------------------------------------|
| `crates/`        | Library crates (math, fractal, gpu, render, export)   |
| `apps/`          | `mellow-gui` (interactive) and `mellow-cli` (headless) |
| `scenes/`        | Example and test locations (from Phase 2)             |
| `tools/`         | Optional Python helpers (later; not needed to build or run) |
| `documentation/` | Architecture and design documentation                 |
| `docs/plans/`    | Local implementation plans (gitignored)               |
