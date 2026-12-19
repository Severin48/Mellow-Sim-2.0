//! `mellow`: headless renders of stills and videos from scene files.

#![allow(clippy::print_stdout)] // a CLI prints to stdout by design

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use mellow_gpu::{AdapterReport, GpuContext, wgpu};
use mellow_render::{
    AUTO_MAX_ITER_MIN, CosinePalette, DirectKernel, Field, View, colorize, render_cpu_cancellable,
    suggest_max_iter,
};

/// Largest accepted image side, to catch typos before a huge allocation.
const MAX_SIDE: u32 = 32_768;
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
    /// Render a still image to PNG (single-threaded CPU, direct f64 with interior checks).
    Render(RenderArgs),
}

#[derive(Debug, Args)]
struct RenderArgs {
    /// View center as RE,IM. For a negative real part write `--center=-0.75,0`.
    #[arg(long, value_parser = parse_center, allow_hyphen_values = true, default_value = "-0.75,0")]
    center: (f64, f64),
    /// Magnification relative to the home view (1 = 3.0 units tall).
    #[arg(long, value_parser = parse_zoom, default_value = "1")]
    zoom: f64,
    /// Image size as WIDTHxHEIGHT.
    #[arg(long, value_parser = parse_size, default_value = "1280x720")]
    size: (u32, u32),
    /// Maximum iterations per pixel, or `auto` to pick it from preview renders.
    #[arg(long, value_parser = parse_max_iter, default_value = "1000")]
    max_iter: MaxIter,
    /// Use the plain Phase 1 loop without interior checks (for comparisons).
    #[arg(long)]
    plain: bool,
    /// Output PNG path. Missing parent directories are created.
    #[arg(short, long, default_value = "output/render.png")]
    output: PathBuf,
}

/// The `--max-iter` value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaxIter {
    Fixed(u32),
    Auto,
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

fn render(args: &RenderArgs) -> Result<()> {
    let (width, height) = args.size;
    let view = View {
        center_re: args.center.0,
        center_im: args.center.1,
        zoom: args.zoom,
        width,
        height,
    };

    let kernel = if args.plain {
        DirectKernel::Plain
    } else {
        DirectKernel::Checked
    };
    let max_iter = match args.max_iter {
        MaxIter::Fixed(n) => n,
        MaxIter::Auto => {
            let start = Instant::now();
            let (n, rounds) = auto_max_iter(&view, kernel);
            println!(
                "auto max_iter {n} after {rounds} preview renders ({:.1} ms)",
                ms(start.elapsed())
            );
            n
        }
    };

    let start = Instant::now();
    let field = render_field(&view, max_iter, kernel);
    let iteration = start.elapsed();

    let start = Instant::now();
    let rgba = colorize(&field, &CosinePalette::DEFAULT);
    let coloring = start.elapsed();

    if let Some(dir) = args.output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("cannot create directory {}", dir.display()))?;
    }
    image::save_buffer(
        &args.output,
        &rgba,
        width,
        height,
        image::ExtendedColorType::Rgba8,
    )
    .with_context(|| format!("cannot write {}", args.output.display()))?;

    let (_, periodic, unresolved) = field.class_counts();
    #[allow(clippy::cast_precision_loss)] // percentages for display
    let pct = |n: usize| 100.0 * n as f64 / field.mu.len() as f64;
    println!(
        "{width}x{height}, max_iter {max_iter}, {kernel:?} kernel, center ({:.17}, {:.17}), zoom {:e}",
        view.center_re, view.center_im, view.zoom
    );
    println!(
        "iteration {:.1} ms, coloring {:.1} ms, interior {:.1}% ({:.1}% proven, {:.1}% hit max_iter)",
        ms(iteration),
        ms(coloring),
        pct(periodic + unresolved),
        pct(periodic),
        pct(unresolved)
    );
    println!("wrote {}", args.output.display());
    Ok(())
}

fn render_field(view: &View, max_iter: u32, kernel: DirectKernel) -> Field {
    render_cpu_cancellable(view, max_iter, kernel, || false)
        .expect("a render that is never cancelled completes")
}

/// Picks the iteration limit for `view` by rendering a small preview of the same region and
/// following [`suggest_max_iter`] until it settles. Returns the limit and the number of preview
/// renders.
fn auto_max_iter(view: &View, kernel: DirectKernel) -> (u32, u32) {
    let mut preview = *view;
    let scale = f64::from(AUTO_PREVIEW_SIDE) / f64::from(view.width.max(view.height));
    if scale < 1.0 {
        // Same region (zoom fixes the visible height), fewer pixels.
        preview.width = scale_side(view.width, scale);
        preview.height = scale_side(view.height, scale);
    }
    let mut max_iter = AUTO_MAX_ITER_MIN;
    for round in 1..=AUTO_MAX_ROUNDS {
        let next = suggest_max_iter(&render_field(&preview, max_iter, kernel));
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

fn parse_center(s: &str) -> Result<(f64, f64), String> {
    let (re, im) = s
        .split_once(',')
        .ok_or_else(|| format!("expected RE,IM (e.g. -0.75,0), got `{s}`"))?;
    let parse = |part: &str, name: &str| -> Result<f64, String> {
        let v: f64 = part
            .trim()
            .parse()
            .map_err(|e| format!("{name} part `{part}`: {e}"))?;
        if v.is_finite() {
            Ok(v)
        } else {
            Err(format!("{name} part must be finite, got `{part}`"))
        }
    };
    Ok((parse(re, "real")?, parse(im, "imaginary")?))
}

fn parse_max_iter(s: &str) -> Result<MaxIter, String> {
    if s.trim().eq_ignore_ascii_case("auto") {
        return Ok(MaxIter::Auto);
    }
    let n: u32 = s
        .trim()
        .parse()
        .map_err(|e| format!("expected a count or `auto`, got `{s}`: {e}"))?;
    if (1..=Field::MAX_ITER_LIMIT).contains(&n) {
        Ok(MaxIter::Fixed(n))
    } else {
        Err(format!(
            "max iterations must be 1..={}, got {n}",
            Field::MAX_ITER_LIMIT
        ))
    }
}

fn parse_zoom(s: &str) -> Result<f64, String> {
    let z: f64 = s.trim().parse().map_err(|e| format!("`{s}`: {e}"))?;
    if z.is_finite() && z > 0.0 {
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

    #[test]
    fn center_parses_negative_and_scientific_values() {
        assert_eq!(parse_center("-0.75,0"), Ok((-0.75, 0.0)));
        assert_eq!(parse_center(" -1e-3 , 2.5 "), Ok((-1e-3, 2.5)));
        assert!(parse_center("-0.75").is_err());
        assert!(parse_center("a,0").is_err());
        assert!(parse_center("inf,0").is_err());
    }

    #[test]
    fn zoom_must_be_positive_and_finite() {
        assert_eq!(parse_zoom("1e12"), Ok(1e12));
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
        let cli = Cli::try_parse_from([
            "mellow",
            "render",
            "--center=-0.5,0.1",
            "--zoom",
            "2",
            "--size",
            "32x16",
            "--max-iter",
            "50",
            "-o",
            "x.png",
        ])
        .unwrap();
        let Command::Render(args) = cli.command else {
            panic!("expected render")
        };
        assert_eq!(args.center, (-0.5, 0.1));
        assert_eq!(args.size, (32, 16));
        assert_eq!(args.max_iter, MaxIter::Fixed(50));
        assert!(!args.plain);
        assert!(Cli::try_parse_from(["mellow", "render", "--max-iter", "0"]).is_err());
        let cli =
            Cli::try_parse_from(["mellow", "render", "--max-iter", "auto", "--plain"]).unwrap();
        let Command::Render(args) = cli.command else {
            panic!("expected render")
        };
        assert_eq!(args.max_iter, MaxIter::Auto);
        assert!(args.plain);
    }

    #[test]
    fn max_iter_parses_counts_and_auto() {
        assert_eq!(parse_max_iter("1000"), Ok(MaxIter::Fixed(1000)));
        assert_eq!(parse_max_iter(" AUTO "), Ok(MaxIter::Auto));
        assert!(parse_max_iter("0").is_err());
        assert!(parse_max_iter("4294967295").is_err());
        assert!(parse_max_iter("lots").is_err());
    }

    #[test]
    fn auto_max_iter_settles_on_a_preview() {
        let view = View {
            center_re: -0.743_643_887_037_158_7,
            center_im: 0.131_825_904_205_311_97,
            zoom: 1e4,
            width: 1280,
            height: 720,
        };
        let (n, rounds) = auto_max_iter(&view, DirectKernel::Checked);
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
