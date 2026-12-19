//! `mellow`: headless renders of stills and videos from scene files.

#![allow(clippy::print_stdout)] // a CLI prints to stdout by design

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use mellow_gpu::{AdapterReport, GpuContext, wgpu};
use mellow_render::{CosinePalette, View, colorize, render_cpu};

/// Largest accepted image side, to catch typos before a huge allocation.
const MAX_SIDE: u32 = 32_768;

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
    /// Render a still image to PNG (single-threaded CPU, direct f64).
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
    /// Maximum iterations per pixel.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..), default_value = "1000")]
    max_iter: u32,
    /// Output PNG path. Missing parent directories are created.
    #[arg(short, long, default_value = "output/render.png")]
    output: PathBuf,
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

    let start = Instant::now();
    let field = render_cpu(&view, args.max_iter);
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

    let interior = field.mu.iter().filter(|m| m.is_nan()).count();
    #[allow(clippy::cast_precision_loss)] // a percentage for display
    let interior_pct = 100.0 * interior as f64 / field.mu.len() as f64;
    println!(
        "{width}x{height}, max_iter {}, center ({:.17}, {:.17}), zoom {:e}",
        args.max_iter, view.center_re, view.center_im, view.zoom
    );
    println!(
        "iteration {:.1} ms, coloring {:.1} ms, interior {interior_pct:.1}%",
        ms(iteration),
        ms(coloring)
    );
    println!("wrote {}", args.output.display());
    Ok(())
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
        assert_eq!(args.max_iter, 50);
        assert!(Cli::try_parse_from(["mellow", "render", "--max-iter", "0"]).is_err());
    }

    #[test]
    fn clap_definition_is_valid() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }
}
