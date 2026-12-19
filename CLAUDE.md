# Mellow Sim 2.0: notes for Claude

A deep-zoom Mandelbrot explorer in Rust (wgpu compute + egui GUI). The design is in
`documentation/architecture.md`, which has numbered sections. Read only the sections you need:
`grep -n "^#" documentation/architecture.md` gives the index.

## Continuing work
- **Start here:** `docs/plans/checklist.md` (current phase, next step, handoff notes).
- Step details: `docs/plans/NN-<phase>.md`. Read only the `### P<phase>.<n>` section you work on.
- Phase goals: `docs/plans/00-roadmap.md`. Needed only when planning a new phase.
- `docs/plans/` is **gitignored** (it exists only on this machine).
- Implement with `/implement-step [step-id] [commit]`: one step per run, and it updates the checklist.
- Build order is fixed: first light → math performance (single-threaded) → parallelism
  (rayon + GPU) → prettify → export/video → the rest. Don't pull later-phase work forward;
  add it to the plan instead.

## Crate map
| Crate | Role |
|---|---|
| `crates/mellow-math` | `FloatExp`, `BigFloat` trait (`Big` = astro-float, `DashuFloat` alt), complex types |
| `crates/mellow-fractal` | Iteration math, reference orbits, nucleus finding, perturbation, BLA, ground truth (no GPU deps) |
| `crates/mellow-gpu` | wgpu device/adapter selection (`select_adapter`, `device_descriptor`), compute pipelines |
| `crates/mellow-render` | View (BigFloat center), tiers, Scene TOML, `RenderCache` (reference/BLA reuse), CPU field render, coloring |
| `crates/mellow-export` | PNG/EXR, ffmpeg video |
| `apps/mellow-gui` | eframe app (`mellow-gui [SCENE.toml]`); shares the GPU device through `GpuContext::from_parts` |
| `apps/mellow-cli` | Binary `mellow`: `gpu` (adapter report), `render` (PNG still, CPU; `--scene`, `--save-scene`, `--tier`, `--max-iter auto`, `--plain`, `--reference auto\|center`, `--no-bla`, `--no-interior`), `nucleus` (find a minibrot near a view; `--save-scene`) |

Internal crates are listed commented out in the root `[workspace.dependencies]`. Uncomment one
when it is first used (cargo warns about unused workspace dependencies).

## Checks (all must pass before a step counts as done)
```
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
Render outputs go to `output/` (gitignored). Commit only when the user asks.
Test locations are `scenes/test/*.toml`; `crates/mellow-render/tests/scenes_ground_truth.rs`
checks each against BigFloat ground truth (~15 s, part of `cargo test`).
Benchmarks: `cargo bench -p <crate> --bench <name> -- <criterion args>` (benches: `mellow-math`
`bigfloat`, `mellow-fractal` `escape` and `perturb`). Without `--bench`, the criterion args
reach the lib's test harness and fail.

## Gotchas
- `wgpu` must be the same version eframe uses (now wgpu 30 / eframe 0.38). Bump them together.
  Check with `cargo tree -i wgpu`.
- Crate APIs move fast and may be newer than your knowledge. When unsure, read the source in
  `~/.cargo/registry/src/index.crates.io-*/<crate>-<ver>/` instead of guessing.
- eframe 0.38: implement `App::ui(&mut self, ui, frame)`, not `update`. Panels use `.show(ui, …)`.
- Windows: only the Vulkan backend exposes f64/f16/subgroups (DX12 has none). The adapter
  ranking prefers Vulkan/Metal.
- Max storage-buffer binding is 2 GiB (max buffer 4 GiB): large GPU data must be segmented.
- The default log filter silences `wgpu_hal` warnings (Vulkan overlay layers spam them).
  `RUST_LOG=info,mellow_gui=debug,wgpu_hal=error` logs every GUI frame (size, time): handy to
  check the GUI without seeing it.
- Shells: PowerShell 5.1 (no `&&`) and Git Bash are both available.
- `astro_float::BigFloat::precision()` counts *significant* bits (0 for zero). `AstroFloat`
  uses `mantissa_max_bit_len` instead; an operation at precision 0 gives NaN.
