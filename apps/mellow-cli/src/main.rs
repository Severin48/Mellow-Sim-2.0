//! `mellow`: headless renders of stills and videos from scene files.

#![allow(clippy::print_stdout)] // a CLI prints to stdout by design

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use mellow_gpu::{AdapterReport, GpuContext, wgpu};
use mellow_math::{Big, BigComplex, BigFloat, FloatExp};
use mellow_render::{
    AUTO_MAX_ITER_MIN, CosinePalette, DirectKernel, Field, MAX_SIDE, MaxIter, RenderOptions, Scene,
    Tier, View, colorize, format_big, render_cpu_cancellable, suggest_max_iter, tidy_decimal,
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
}

#[derive(Debug, Args)]
struct RenderArgs {
    /// Scene file (TOML) to render. The flags below override its values.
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
    /// Force an iteration method (`direct`, `f64`, `floatexp`) instead of choosing by depth.
    #[arg(long)]
    tier: Option<Tier>,
    /// Use the plain Phase 1 loop without interior checks in the direct tier (for comparisons).
    #[arg(long)]
    plain: bool,
    /// Output PNG path. Missing parent directories are created.
    #[arg(short, long, default_value = "output/render.png")]
    output: PathBuf,
    /// Also save the rendered scene (after the overrides) to this TOML file.
    #[arg(long)]
    save_scene: Option<PathBuf>,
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
fn build_scene(args: &RenderArgs) -> Result<Scene> {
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
    let scene = build_scene(args)?;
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
    };
    let max_iter = match scene.max_iter {
        MaxIter::Fixed(n) => n,
        MaxIter::Auto => {
            let start = Instant::now();
            let (n, rounds) = auto_max_iter(view, options);
            println!(
                "auto max_iter {n} after {rounds} preview renders ({:.1} ms)",
                ms(start.elapsed())
            );
            n
        }
    };

    let start = Instant::now();
    let field = render_field(view, max_iter, options);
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
        println!(
            "tier {}: reference {} iterates ({}) in {:.1} ms",
            st.tier.label(),
            st.reference_len,
            if st.reference_escaped {
                "escaped"
            } else {
                "bounded"
            },
            ms(st.reference_time),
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

fn render_field(view: &View, max_iter: u32, options: RenderOptions) -> Field {
    render_cpu_cancellable(view, max_iter, options, || false)
        .expect("a render that is never cancelled completes")
}

/// Picks the iteration limit for `view` by rendering a small preview of the same region and
/// following [`suggest_max_iter`] until it settles. Returns the limit and the number of preview
/// renders.
fn auto_max_iter(view: &View, options: RenderOptions) -> (u32, u32) {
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
        let next = suggest_max_iter(&render_field(&preview, max_iter, options));
        if next == max_iter {
            return (max_iter, round);
        }
        max_iter = next;
    }
    (max_iter, AUTO_MAX_ROUNDS)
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
            Command::Gpu => panic!("expected render"),
        }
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
        assert_eq!(a.center, Some(("-0.5".into(), "0.1".into())));
        assert_eq!(a.size, Some((32, 16)));
        assert_eq!(a.max_iter, Some(MaxIter::Fixed(50)));
        assert_eq!(a.tier, Some(Tier::PerturbFloatExp));
        assert!(!a.plain);
        assert!(Cli::try_parse_from(["mellow", "render", "--max-iter", "0"]).is_err());
        assert!(Cli::try_parse_from(["mellow", "render", "--tier", "gpu"]).is_err());
        let a = args(&["--max-iter", "auto", "--plain"]);
        assert_eq!(a.max_iter, Some(MaxIter::Auto));
        assert!(a.plain);
    }

    #[test]
    fn flags_override_the_scene() {
        let dir = std::env::temp_dir().join(format!("mellow-cli-{}", std::process::id()));
        let path = dir.join("s.toml");
        let mut scene = Scene::new(View::from_f64(0.0, 1.0, 1e50, 64, 36), MaxIter::Auto);
        scene.description = "test".into();
        scene.save(&path).unwrap();
        let p = path.to_str().unwrap();

        let from_file = build_scene(&args(&["--scene", p])).unwrap();
        assert_eq!(from_file.max_iter, MaxIter::Auto);
        assert_eq!((from_file.view.width, from_file.view.height), (64, 36));
        assert_eq!(from_file.description, "test");

        let over = build_scene(&args(&["--scene", p, "--size", "8x4", "--max-iter", "9"])).unwrap();
        assert_eq!((over.view.width, over.view.height), (8, 4));
        assert_eq!(over.max_iter, MaxIter::Fixed(9));
        assert_eq!(over.view.pixel_offset_of(&from_file.view), (0.0, 0.0));

        let moved =
            build_scene(&args(&["--scene", p, "--center=0,-1", "--zoom", "1e300"])).unwrap();
        assert!(moved.view.center.im.to_f64() == -1.0 && moved.view.precision() > 1000);

        let home = build_scene(&args(&[])).unwrap();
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
        let (n, rounds) = auto_max_iter(&view, RenderOptions::default());
        assert!(rounds < AUTO_MAX_ROUNDS, "did not settle");
        assert!((AUTO_MAX_ITER_MIN..=100_000).contains(&n), "{n}");
        assert_eq!(scale_side(720, 0.25), 180);
        assert_eq!(scale_side(1, 0.01), 1);
    }

    #[test]
    fn clap_definition_is_valid() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }
}
