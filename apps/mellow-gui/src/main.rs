//! Mellow Sim 2.0: interactive deep-zoom explorer.
//!
//! Usage: `mellow-gui [SCENE.toml]` opens the scene file if one is given.

mod app;
mod worker;

use std::sync::Arc;

use eframe::egui;
use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};

/// wgpu_hal warns about every third-party Vulkan layer (e.g. overlays); keep those quiet.
const DEFAULT_LOG_FILTER: &str = "info,wgpu_hal=error,wgpu_core=warn,naga=warn";

fn main() -> eframe::Result {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(DEFAULT_LOG_FILTER))
        .init();
    let scene = std::env::args().nth(1);

    // Same adapter choice and device settings as the headless renderer.
    let wgpu_setup = WgpuSetupCreateNew {
        native_adapter_selector: Some(Arc::new(|adapters, surface| {
            mellow_gpu::select_adapter(adapters, surface)
                .ok_or_else(|| "no usable GPU adapter".to_owned())
        })),
        device_descriptor: Arc::new(mellow_gpu::device_descriptor),
        ..WgpuSetupCreateNew::without_display_handle()
    };
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: WgpuConfiguration {
            wgpu_setup: WgpuSetup::CreateNew(wgpu_setup),
            ..Default::default()
        },
        viewport: egui::ViewportBuilder::default()
            .with_title("Mellow Sim 2.0")
            .with_inner_size([1280.0, 720.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Mellow Sim 2.0",
        options,
        Box::new(|cc| Ok(Box::new(app::MellowApp::new(cc, scene)))),
    )
}
