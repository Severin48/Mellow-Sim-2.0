//! `mellow`: headless renders of stills and videos from scene files.

#![allow(clippy::print_stdout)] // a CLI prints to stdout by design

use anyhow::Result;
use clap::{Parser, Subcommand};
use mellow_gpu::{AdapterReport, GpuContext, wgpu};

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
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(
        env_logger::Env::default()
            .default_filter_or("info,wgpu_hal=error,wgpu_core=warn,naga=warn"),
    )
    .init();
    match Cli::parse().command {
        Command::Gpu => gpu_info(),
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
