//! `mellow`: headless renders of stills and videos from scene files.

#![allow(clippy::print_stdout)] // a CLI prints to stdout by design

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use mellow_fractal::{find_nucleus, newton_nucleus, periodic_reference, size_estimate};
use mellow_gpu::{AdapterReport, GpuContext, wgpu};
use mellow_math::{Big, BigComplex, BigFloat, FloatExp};
use mellow_render::{
    AUTO_MAX_ITER_MIN, CosinePalette, DirectKernel, Field, MAX_SIDE, MaxIter, ReferenceMode,
    RenderCache, RenderOptions, Scene, Tier, View, colorize, format_big, render_cpu_cached,
    suggest_max_iter, tidy_decimal,
};

/// Longest side of the preview that `--max-iter auto` iterates on before the final render.
const AUTO_PREVIEW_SIDE: u32 = 320;
/// Most preview renders `--max-iter auto` runs before it settles.
const AUTO_MAX_ROUNDS: u32 = 16;

#[derive(Debug, Parser)]
#[command(name = "mellow", version, about = "Mellow Sim 2.0 headless renderer")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// List GPU adapters and the device the renderer would use.
    Gpu,
    /// Render a still image to PNG (single-threaded CPU; direct f64 or perturbation by depth).
    Render(RenderArgs),
    /// Find the lowest-period minibrot (nucleus) in a view, e.g. to make deep test scenes.
    Nucleus(NucleusArgs),
}

/// The view to work on: a scene file, overridden by the flags.
#[derive(Debug, Args)]
struct SceneArgs {
    /// Scene file (TOML). The flags below override its values.
    #[arg(long)]
    scene: Option<PathBuf>,
    /// View center as RE,IM decimals of any length. For a negative real part write
    /// `--center=-0.75,0`. Default: the scene's, else -0.75,0.
    #[arg(long, value_parser = parse_center, allow_hyphen_values = true)]
    center: Option<(String, String)>,
    /// Magnification relative to the home view (1 = 3.0 units tall), e.g. `1e1000`.
    /// Default: the scene's, else 1.
    #[arg(long, value_parser = parse_zoom)]
    zoom: Option<FloatExp>,
    /// Image size as WIDTHxHEIGHT. Default: the scene's, else 1280x720.
    #[arg(long, value_parser = parse_size)]
    size: Option<(u32, u32)>,
    /// Maximum iterations per pixel, or `auto` to pick it from preview renders.
    /// Default: the scene's, else 1000.
    #[arg(long)]
    max_iter: Option<MaxIter>,
}

#[derive(Debug, Args)]
struct RenderArgs {
    #[command(flatten)]
    view: SceneArgs,
    /// Force an iteration method (`direct`, `f64`, `floatexp`) instead of choosing by depth.
    #[arg(long)]
    tier: Option<Tier>,
    /// Use the plain Phase 1 loop without interior checks in the direct tier (for comparisons).
    #[arg(long)]
    plain: bool,
    /// Reference point of the perturbation tiers: `auto` (a nucleus in the view if found,
    /// else the center) or `center`.
    #[arg(long, default_value = "auto")]
    reference: ReferenceMode,
    /// Turn off BLA (bilinear approximation) in the perturbation tiers.
    #[arg(long)]
    no_bla: bool,
    /// Turn off interior checks (cycle detection) in the perturbation tiers.
    #[arg(long)]
    no_interior: bool,
    /// Output PNG path. Missing parent directories are created.
    #[arg(short, long, default_value = "output/render.png")]
    output: PathBuf,
    /// Also save the rendered scene (after the overrides) to this TOML file.
    #[arg(long)]
    save_scene: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct NucleusArgs {
    #[command(flatten)]
    view: SceneArgs,
    /// Highest period to look for. Default: the view's max_iter (1000 for `auto`).
    #[arg(long)]
    max_period: Option<u32>,
    /// Save a scene centered on the nucleus to this TOML file (same size and max_iter).
    #[arg(long)]
    save_scene: Option<PathBuf>,
    /// Zoom of the saved scene. Default: the minibrot fills a third of the view height.
    #[arg(long, value_parser = parse_zoom)]
    scene_zoom: Option<FloatExp>,
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(
        env_logger::Env::default()
            .default_filter_or("info,wgpu_hal=error,wgpu_core=warn,naga=warn"),
    )
    .init();
    match Cli::parse().command {
        Command::Gpu => gpu_info(),
        Command::Render(args) => render(&args),
        Command::Nucleus(args) => nucleus(&args),
    }
}

fn gpu_info() -> Result<()> {
    let instance = mellow_gpu::create_instance();
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    println!("Adapters:");
    for adapter in &adapters {
        println!("- {}", AdapterReport::of(adapter));
    }
    let ctx = pollster::block_on(GpuContext::new_headless(&instance))?;
    let info = ctx.adapter.get_info();
    println!("\nSelected: {} ({:?})", info.name, info.backend);
    println!("Enabled features: {:?}", ctx.device.features());
    println!(
        "Max storage binding: {} MiB",
        ctx.device.limits().max_storage_buffer_binding_size / (1024 * 1024)
    );
    Ok(())
}

/// The scene to render: the `--scene` file (or the home view), with the flags applied.
fn build_scene(args: &SceneArgs) -> Result<Scene> {
    let mut scene = match &args.scene {
        Some(path) => Scene::load(path).with_context(|| format!("loading {}", path.display()))?,
        None => Scene::new(View::home(1280, 720), MaxIter::Fixed(1000)),
    };
    let (width, height) = args.size.unwrap_or((scene.view.width, scene.view.height));
    let zoom = args.zoom.unwrap_or(scene.view.zoom);
    let center = match &args.center {
        Some((re, im)) => {
            // Parse at the final view's precision (View::new would only round further).
            let probe = View::new(BigComplex::zero(64), zoom, width, height);
            BigComplex::<Big>::parse(re, im, probe.precision())?
        }
        None => scene.view.center.clone(),
    };
    scene.view = View::new(center, zoom, width, height);
    if let Some(m) = args.max_iter {
        scene.max_iter = m;
    }
    Ok(scene)
}

fn render(args: &RenderArgs) -> Result<()> {
    let scene = build_scene(&args.view)?;
    let view = &scene.view;
    let palette = CosinePalette::by_name(&scene.palette).unwrap_or_else(|| {
        log::warn!("unknown palette `{}`, using the default", scene.palette);
        CosinePalette::DEFAULT
    });
    let options = RenderOptions {
        kernel: if args.plain {
            DirectKernel::Plain
        } else {
            DirectKernel::Checked
        },
        // The previews of `--max-iter auto` have larger pixels: keep them on the same tier.
        tier: Some(
            args.tier
                .unwrap_or_else(|| Tier::for_spacing(view.spacing())),
        ),
        reference: args.reference,
        bla: !args.no_bla,
        interior: !args.no_interior,
    };
    // The previews of `--max-iter auto` share the reference with the final render.
    let mut cache = RenderCache::new();
    let max_iter = match scene.max_iter {
        MaxIter::Fixed(n) => n,
        MaxIter::Auto => {
            let start = Instant::now();
            let (n, rounds) = auto_max_iter(view, options, &mut cache);
            println!(
                "auto max_iter {n} after {rounds} preview renders ({:.1} ms)",
                ms(start.elapsed())
            );
            n
        }
    };

    let start = Instant::now();
    let field = render_field(view, max_iter, options, &mut cache);
    let iteration = start.elapsed();

    let start = Instant::now();
    let rgba = colorize(&field, &palette);
    let coloring = start.elapsed();

    if let Some(dir) = args.output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("cannot create directory {}", dir.display()))?;
    }
    image::save_buffer(
        &args.output,
        &rgba,
        view.width,
        view.height,
        image::ExtendedColorType::Rgba8,
    )
    .with_context(|| format!("cannot write {}", args.output.display()))?;

    let (_, periodic, unresolved) = field.class_counts();
    #[allow(clippy::cast_precision_loss)] // percentages for display
    let pct = |n: usize| 100.0 * n as f64 / field.mu.len() as f64;
    let st = &field.stats;
    println!(
        "{}x{}, max_iter {max_iter}, zoom {}, center ({}, {}), {} bits",
        view.width,
        view.height,
        tidy_decimal(&view.zoom.to_string()),
        format_big(&view.center.re, Some(20)),
        format_big(&view.center.im, Some(20)),
        view.precision(),
    );
    if st.tier.is_perturbation() {
        let kind = match st.period {
            Some(p) => format!(
                "nucleus of period {p} at ({:.1}, {:.1}) px",
                st.reference_offset.0, st.reference_offset.1
            ),
            None if st.reference_escaped => "center, escaped".to_owned(),
            None => "center, bounded".to_owned(),
        };
        println!(
            "tier {}: reference {} iterates ({kind}) in {:.1} ms{}; BLA {}",
            st.tier.label(),
            st.reference_len,
            ms(st.reference_time),
            if st.reference_reused { ", reused" } else { "" },
            if st.bla_levels > 0 {
                format!(
                    "{} levels, built in {:.1} ms",
                    st.bla_levels,
                    ms(st.bla_time)
                )
            } else {
                "off".to_owned()
            },
        );
    } else {
        println!("tier {}, {:?} kernel", st.tier.label(), options.kernel);
    }
    println!(
        "iteration {:.1} ms, coloring {:.1} ms, interior {:.1}% ({:.1}% proven, {:.1}% hit max_iter)",
        ms(iteration),
        ms(coloring),
        pct(periodic + unresolved),
        pct(periodic),
        pct(unresolved)
    );
    println!("wrote {}", args.output.display());
    if let Some(path) = &args.save_scene {
        scene
            .save(path)
            .with_context(|| format!("saving {}", path.display()))?;
        println!("saved scene {}", path.display());
    }
    Ok(())
}

fn render_field(
    view: &View,
    max_iter: u32,
    options: RenderOptions,
    cache: &mut RenderCache,
) -> Field {
    render_cpu_cached(view, max_iter, options, cache, || false)
        .expect("a render that is never cancelled completes")
}

/// Picks the iteration limit for `view` by rendering a small preview of the same region and
/// following [`suggest_max_iter`] until it settles. Returns the limit and the number of preview
/// renders.
fn auto_max_iter(view: &View, options: RenderOptions, cache: &mut RenderCache) -> (u32, u32) {
    let mut preview = view.clone();
    let scale = f64::from(AUTO_PREVIEW_SIDE) / f64::from(view.width.max(view.height));
    if scale < 1.0 {
        // Same region (zoom fixes the visible height), fewer pixels.
        preview = View::new(
            view.center.clone(),
            view.zoom,
            scale_side(view.width, scale),
            scale_side(view.height, scale),
        );
    }
    let mut max_iter = AUTO_MAX_ITER_MIN;
    for round in 1..=AUTO_MAX_ROUNDS {
        let next = suggest_max_iter(&render_field(&preview, max_iter, options, cache));
        if next == max_iter {
            return (max_iter, round);
        }
        max_iter = next;
    }
    (max_iter, AUTO_MAX_ROUNDS)
}

/// `mellow nucleus`: the lowest-period nucleus in the view, its size, and optionally a scene
/// around it.
fn nucleus(args: &NucleusArgs) -> Result<()> {
    let scene = build_scene(&args.view)?;
    let view = &scene.view;
    let max_period = args.max_period.unwrap_or(match scene.max_iter {
        MaxIter::Fixed(n) => n,
        MaxIter::Auto => 1000,
    });
    let s = view.spacing();
    let radius = s * FloatExp::from_f64(0.5 * f64::from(view.width).hypot(f64::from(view.height)));
    let start = Instant::now();
    let found = find_nucleus(&view.center, radius, max_period, || false)
        .expect("never cancelled")
        .context(
            "no nucleus found (the view center escapes, or the period exceeds --max-period)",
        )?;
    let elapsed = start.elapsed();
    let orbit = periodic_reference(&found.c, found.period, || false)
        .context("Newton converged to a point that escapes")?;
    let size = size_estimate(&orbit).expect("a periodic orbit");
    let off = found.c.sub(&view.center).to_floatexp();
    println!(
        "period {} after {} Newton steps ({:.1} ms), {} bits",
        found.period,
        found.newton_steps,
        ms(elapsed),
        view.precision()
    );
    println!("nucleus re {}", format_big(&found.c.re, None));
    println!("        im {}", format_big(&found.c.im, None));
    println!(
        "offset from the view center: ({:.1}, {:.1}) px",
        (off.re / s).to_f64(),
        (off.im / s).to_f64()
    );
    // The minibrot fills a third of the view height at zoom 1/|size| (height 3/zoom).
    let fill = FloatExp::ONE / size.norm();
    println!(
        "minibrot size {:.3}, angle {:.1}°: zoom {:.3} shows it at a third of the height",
        size.norm(),
        size.im.to_f64().atan2(size.re.to_f64()).to_degrees(),
        fill
    );
    if let Some(path) = &args.save_scene {
        let zoom = args.scene_zoom.unwrap_or(fill);
        // A deeper scene needs the nucleus to more bits than the search used: refine it.
        let probe = View::new(found.c.clone(), zoom, view.width, view.height);
        let mut c = found.c.clone();
        if probe.precision() > view.precision() {
            let bits = probe.precision();
            c.re.set_precision(bits);
            c.im.set_precision(bits);
            let tolerance = FloatExp::ONE.mul_pow2(16 - i32::try_from(bits).unwrap_or(i32::MAX));
            c = newton_nucleus(&c, found.period, tolerance, || false)
                .expect("never cancelled")
                .context("refining the nucleus at the scene's precision failed")?
                .0;
            println!("refined to {bits} bits: re {}", format_big(&c.re, Some(40)));
            println!("                  im {}", format_big(&c.im, Some(40)));
        }
        let mut out = Scene::new(View::new(c, zoom, view.width, view.height), scene.max_iter);
        out.description = format!(
            "Nucleus of period {} (minibrot size {:.3}), zoom {:.3}.",
            found.period,
            size.norm(),
            zoom
        );
        out.source = "mellow nucleus".to_owned();
        out.save(path)
            .with_context(|| format!("saving {}", path.display()))?;
        println!("saved scene {}", path.display());
    }
    Ok(())
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // a small positive pixel count
fn scale_side(side: u32, scale: f64) -> u32 {
    ((f64::from(side) * scale).round() as u32).max(1)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn parse_center(s: &str) -> Result<(String, String), String> {
    let (re, im) = s
        .split_once(',')
        .ok_or_else(|| format!("expected RE,IM (e.g. -0.75,0), got `{s}`"))?;
    let check = |part: &str, name: &str| -> Result<String, String> {
        Big::parse(part, 64).map_err(|e| format!("{name} part: {e}"))?;
        Ok(part.trim().to_owned())
    };
    Ok((check(re, "real")?, check(im, "imaginary")?))
}

fn parse_zoom(s: &str) -> Result<FloatExp, String> {
    let z: FloatExp = s.trim().parse().map_err(|e| format!("`{s}`: {e}"))?;
    if z > FloatExp::ZERO && z.mantissa().is_finite() {
        Ok(z)
    } else {
        Err(format!("zoom must be a positive finite number, got `{s}`"))
    }
}

fn parse_size(s: &str) -> Result<(u32, u32), String> {
    let (w, h) = s
        .split_once(['x', 'X'])
        .ok_or_else(|| format!("expected WIDTHxHEIGHT (e.g. 1280x720), got `{s}`"))?;
    let parse = |part: &str| -> Result<u32, String> {
        let v: u32 = part
            .trim()
            .parse()
            .map_err(|e| format!("`{part}` in `{s}`: {e}"))?;
        if (1..=MAX_SIDE).contains(&v) {
            Ok(v)
        } else {
            Err(format!("each side must be 1..={MAX_SIDE}, got {v}"))
        }
    };
    Ok((parse(w)?, parse(h)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> RenderArgs {
        let mut all = vec!["mellow", "render"];
        all.extend(list);
        match Cli::try_parse_from(all).unwrap().command {
            Command::Render(args) => args,
            _ => panic!("expected render"),
        }
    }

    fn scene_args(list: &[&str]) -> SceneArgs {
        args(list).view
    }

    #[test]
    fn center_parses_negative_long_and_scientific_values() {
        let c = |re: &str, im: &str| Ok((re.to_owned(), im.to_owned()));
        assert_eq!(parse_center("-0.75,0"), c("-0.75", "0"));
        assert_eq!(parse_center(" -1e-3 , 2.5 "), c("-1e-3", "2.5"));
        let long = "-0.743643887037158704752191506114774";
        assert_eq!(parse_center(&format!("{long},1e-500")), c(long, "1e-500"));
        assert!(parse_center("-0.75").is_err());
        assert!(parse_center("a,0").is_err());
        assert!(parse_center("inf,0").is_err());
    }

    #[test]
    fn zoom_must_be_positive_and_finite() {
        assert_eq!(parse_zoom("1e12"), Ok(FloatExp::from_f64(1e12)));
        assert!(parse_zoom("1e1000").unwrap().log2() > 3000.0);
        assert!(parse_zoom("0").is_err());
        assert!(parse_zoom("-2").is_err());
        assert!(parse_zoom("NaN").is_err());
    }

    #[test]
    fn size_parses_and_rejects_bad_sides() {
        assert_eq!(parse_size("1280x720"), Ok((1280, 720)));
        assert_eq!(parse_size("64X36"), Ok((64, 36)));
        assert!(parse_size("1280").is_err());
        assert!(parse_size("0x720").is_err());
        assert!(parse_size("100000x10").is_err());
    }

    #[test]
    fn cli_accepts_render_flags() {
        let a = args(&[
            "--center=-0.5,0.1",
            "--zoom",
            "2",
            "--size",
            "32x16",
            "--max-iter",
            "50",
            "--tier",
            "floatexp",
            "-o",
            "x.png",
        ]);
        assert_eq!(a.view.center, Some(("-0.5".into(), "0.1".into())));
        assert_eq!(a.view.size, Some((32, 16)));
        assert_eq!(a.view.max_iter, Some(MaxIter::Fixed(50)));
        assert_eq!(a.tier, Some(Tier::PerturbFloatExp));
        assert!(!a.plain && !a.no_bla && !a.no_interior);
        assert_eq!(a.reference, ReferenceMode::Auto);
        assert!(Cli::try_parse_from(["mellow", "render", "--max-iter", "0"]).is_err());
        assert!(Cli::try_parse_from(["mellow", "render", "--tier", "gpu"]).is_err());
        let a = args(&[
            "--max-iter",
            "auto",
            "--plain",
            "--reference",
            "center",
            "--no-bla",
            "--no-interior",
        ]);
        assert_eq!(a.view.max_iter, Some(MaxIter::Auto));
        assert!(a.plain && a.no_bla && a.no_interior);
        assert_eq!(a.reference, ReferenceMode::Center);
        assert!(Cli::try_parse_from(["mellow", "render", "--reference", "x"]).is_err());
        let n = Cli::try_parse_from(["mellow", "nucleus", "--zoom", "1e6", "--max-period", "99"]);
        match n.unwrap().command {
            Command::Nucleus(n) => assert_eq!(n.max_period, Some(99)),
            _ => panic!("expected nucleus"),
        }
    }

    #[test]
    fn flags_override_the_scene() {
        let dir = std::env::temp_dir().join(format!("mellow-cli-{}", std::process::id()));
        let path = dir.join("s.toml");
        let mut scene = Scene::new(View::from_f64(0.0, 1.0, 1e50, 64, 36), MaxIter::Auto);
        scene.description = "test".into();
        scene.save(&path).unwrap();
        let p = path.to_str().unwrap();

        let from_file = build_scene(&scene_args(&["--scene", p])).unwrap();
        assert_eq!(from_file.max_iter, MaxIter::Auto);
        assert_eq!((from_file.view.width, from_file.view.height), (64, 36));
        assert_eq!(from_file.description, "test");

        let over = build_scene(&scene_args(&[
            "--scene",
            p,
            "--size",
            "8x4",
            "--max-iter",
            "9",
        ]))
        .unwrap();
        assert_eq!((over.view.width, over.view.height), (8, 4));
        assert_eq!(over.max_iter, MaxIter::Fixed(9));
        assert_eq!(over.view.pixel_offset_of(&from_file.view), (0.0, 0.0));

        let moved = build_scene(&scene_args(&[
            "--scene",
            p,
            "--center=0,-1",
            "--zoom",
            "1e300",
        ]))
        .unwrap();
        assert!(moved.view.center.im.to_f64() == -1.0 && moved.view.precision() > 1000);

        let home = build_scene(&scene_args(&[])).unwrap();
        assert_eq!(home.view, View::home(1280, 720));
        assert_eq!(home.max_iter, MaxIter::Fixed(1000));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn auto_max_iter_settles_on_a_preview() {
        let view = View::from_f64(
            -0.743_643_887_037_158_7,
            0.131_825_904_205_311_97,
            1e4,
            1280,
            720,
        );
        let (n, rounds) = auto_max_iter(&view, RenderOptions::default(), &mut RenderCache::new());
        assert!(rounds < AUTO_MAX_ROUNDS, "did not settle");
        assert!((AUTO_MAX_ITER_MIN..=100_000).contains(&n), "{n}");
        assert_eq!(scale_side(720, 0.25), 180);
        assert_eq!(scale_side(1, 0.01), 1);
    }

    #[test]
    fn nucleus_command_saves_a_scene_around_the_minibrot() {
        let dir = std::env::temp_dir().join(format!("mellow-nucleus-{}", std::process::id()));
        let path = dir.join("mini.toml");
        let cli = Cli::try_parse_from([
            "mellow",
            "nucleus",
            "--center=-0.743643887037158704752191506114774,0.131825904205311970493132056385139",
            "--zoom",
            "1e6",
            "--size",
            "320x180",
            "--save-scene",
            path.to_str().unwrap(),
        ])
        .unwrap();
        let Command::Nucleus(args) = cli.command else {
            panic!("expected nucleus")
        };
        nucleus(&args).unwrap();
        let scene = Scene::load(&path).unwrap();
        assert!(scene.description.contains("period"));
        assert_eq!((scene.view.width, scene.view.height), (320, 180));
        // The minibrot near P (period 39) is about 2.2e-6 wide: zoom ≈ 1 / size ≈ 4.6e5.
        assert!(
            scene.description.contains("period 39"),
            "{}",
            scene.description
        );
        let zoom = scene.view.zoom.to_f64();
        assert!((3e5..7e5).contains(&zoom), "{zoom}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn clap_definition_is_valid() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }
}
