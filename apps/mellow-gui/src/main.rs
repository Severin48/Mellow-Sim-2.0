//! Mellow Sim 2.0: interactive deep-zoom explorer.

use eframe::egui;
use mellow_gpu::{AdapterReport, GpuContext};

use std::sync::Arc;

use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};

/// wgpu_hal warns about every third-party Vulkan layer (e.g. overlays); keep those quiet.
const DEFAULT_LOG_FILTER: &str = "info,wgpu_hal=error,wgpu_core=warn,naga=warn";

fn main() -> eframe::Result {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(DEFAULT_LOG_FILTER))
        .init();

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
        Box::new(|cc| Ok(Box::new(MellowApp::new(cc)))),
    )
}

struct MellowApp {
    gpu: Option<GpuContext>,
    report: Option<AdapterReport>,
}

impl MellowApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        // Share eframe's wgpu device with the renderer.
        let gpu = cc.wgpu_render_state.as_ref().map(|rs| {
            GpuContext::from_parts(rs.adapter.clone(), rs.device.clone(), rs.queue.clone())
        });
        let report = gpu.as_ref().map(GpuContext::report);
        if let Some(r) = &report {
            log::info!("GUI GPU:\n{r}");
        }
        Self { gpu, report }
    }
}

impl eframe::App for MellowApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default_margins().show(ui, |ui| {
            ui.heading("Mellow Sim 2.0");
            ui.label("Project skeleton: the renderer is not implemented yet.");
            ui.separator();
            match (&self.gpu, &self.report) {
                (Some(_), Some(report)) => {
                    ui.monospace(report.to_string());
                }
                _ => {
                    ui.colored_label(egui::Color32::YELLOW, "No wgpu device available.");
                }
            }
        });
    }
}
