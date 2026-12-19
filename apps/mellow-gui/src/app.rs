//! The explorer window: the image in the central panel, controls in a side panel, and an info
//! overlay. Rendering happens on the [`Worker`] thread; this module only handles input and
//! display, so the UI never blocks.

use std::time::Duration;

use eframe::egui;
use mellow_gpu::GpuContext;
use mellow_render::View;

use crate::worker::{RenderRequest, RenderResult, Worker};

/// Zoom factor per mouse-wheel notch.
const ZOOM_PER_NOTCH: f64 = 1.25;
/// Zoom factor per `+`/`-` key press.
const ZOOM_PER_KEY: f64 = 2.0;
/// Iteration limit at startup and after a reset.
const DEFAULT_MAX_ITER: u32 = 1000;
/// Range of the logarithmic max-iteration slider. It must cover the automatic range: egui
/// clamps the bound value whenever the slider is shown, even when disabled.
const MAX_ITER_RANGE: std::ops::RangeInclusive<u32> = 100..=mellow_render::AUTO_MAX_ITER_MAX;

/// Render resolution relative to the screen's physical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolutionScale {
    Full,
    Half,
    Quarter,
}

impl ResolutionScale {
    const ALL: [Self; 3] = [Self::Full, Self::Half, Self::Quarter];

    fn factor(self) -> f32 {
        match self {
            Self::Full => 1.0,
            Self::Half => 0.5,
            Self::Quarter => 0.25,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Full => "1",
            Self::Half => "½",
            Self::Quarter => "¼",
        }
    }
}

/// The frame currently on screen.
struct Shown {
    texture: egui::TextureHandle,
    generation: u64,
    view: View,
    max_iter: u32,
    elapsed: Duration,
}

/// The eframe application.
pub struct MellowApp {
    worker: Worker,
    /// The view the user is looking at; its size is the render size in pixels.
    view: View,
    max_iter: u32,
    /// Follow the worker's suggested iteration limit after each frame.
    auto_iter: bool,
    scale: ResolutionScale,
    /// Generation of the newest request sent.
    generation: u64,
    /// What was last requested, so unchanged frames send nothing.
    requested: Option<(View, u32)>,
    shown: Option<Shown>,
    /// eframe's device, shared for the GPU backend (Phase 3).
    _gpu: Option<GpuContext>,
    /// Adapter name and backend, for the side panel.
    gpu_label: String,
}

impl MellowApp {
    /// Creates the app and starts its render thread.
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        // Share eframe's wgpu device with the renderer.
        let gpu = cc.wgpu_render_state.as_ref().map(|rs| {
            GpuContext::from_parts(rs.adapter.clone(), rs.device.clone(), rs.queue.clone())
        });
        let gpu_label = match gpu.as_ref().map(GpuContext::report) {
            Some(r) => {
                log::info!("GUI GPU:\n{r}");
                format!("{} ({:?})", r.info.name, r.info.backend)
            }
            None => "no wgpu device".to_owned(),
        };
        let ctx = cc.egui_ctx.clone();
        Self {
            worker: Worker::spawn(move || ctx.request_repaint()),
            view: View::home(1, 1),
            max_iter: DEFAULT_MAX_ITER,
            auto_iter: true,
            scale: ResolutionScale::Full,
            generation: 0,
            requested: None,
            shown: None,
            _gpu: gpu,
            gpu_label,
        }
    }

    /// Back to the whole set (keeps the image size). In auto mode the iteration limit starts
    /// over too.
    fn reset(&mut self) {
        self.view = View::home(self.view.width, self.view.height);
        if self.auto_iter {
            self.max_iter = DEFAULT_MAX_ITER;
        }
    }

    /// Takes the newest finished frame from the worker, if it is newer than the one shown.
    fn receive(&mut self, ctx: &egui::Context) {
        let Some(result) = self.worker.poll() else {
            return;
        };
        if self
            .shown
            .as_ref()
            .is_some_and(|s| s.generation >= result.generation)
        {
            return;
        }
        let RenderResult {
            generation,
            view,
            max_iter,
            suggested_max_iter,
            rgba,
            elapsed,
        } = result;
        log::debug!(
            "frame {generation}: {}x{}, {max_iter} iter (suggested {suggested_max_iter}), {:.0} ms",
            view.width,
            view.height,
            elapsed.as_secs_f64() * 1e3
        );
        // Only a frame rendered with the current limit may move it, so one suggestion is applied
        // once; the changed limit then triggers a new request.
        if self.auto_iter && max_iter == self.max_iter {
            self.max_iter = suggested_max_iter;
        }
        let size = [view.width as usize, view.height as usize];
        let image = egui::ColorImage::from_rgba_unmultiplied(size, &rgba);
        let options = egui::TextureOptions::LINEAR;
        let texture = match self.shown.take() {
            Some(mut s) => {
                s.texture.set(image, options);
                s.texture
            }
            None => ctx.load_texture("mandelbrot", image, options),
        };
        self.shown = Some(Shown {
            texture,
            generation,
            view,
            max_iter,
            elapsed,
        });
    }

    /// Sends a request if the view or the iteration limit changed since the last one.
    fn request_if_changed(&mut self) {
        let wanted = (self.view, self.max_iter);
        if self.requested == Some(wanted) {
            return;
        }
        self.generation += 1;
        self.worker.request(RenderRequest {
            generation: self.generation,
            view: self.view,
            max_iter: self.max_iter,
        });
        self.requested = Some(wanted);
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Mellow Sim 2.0");
        ui.separator();
        ui.label("Max iterations");
        ui.checkbox(&mut self.auto_iter, "Auto");
        ui.add_enabled(
            !self.auto_iter,
            egui::Slider::new(&mut self.max_iter, MAX_ITER_RANGE).logarithmic(true),
        );
        ui.add_space(6.0);
        ui.label("Resolution");
        ui.horizontal(|ui| {
            for s in ResolutionScale::ALL {
                ui.selectable_value(&mut self.scale, s, s.label());
            }
        });
        ui.add_space(6.0);
        if ui.button("Reset view").clicked() {
            self.reset();
        }
        ui.separator();
        ui.small("Scroll: zoom at cursor\nDrag: pan\n+ / −: zoom at center\nR: reset");
        ui.separator();
        ui.small(format!("GPU: {}", self.gpu_label));
        ui.small("Renderer: CPU, direct f64 + interior checks, 1 thread");
    }

    /// Handles mouse and keyboard navigation on the image area.
    fn navigate(&mut self, ui: &egui::Ui, response: &egui::Response, px_per_point: f64) {
        let rect = response.rect;
        if let Some(pos) = response.hover_pos() {
            let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta().y, i.zoom_delta()));
            let notches = f64::from(scroll)
                / f64::from(ui.ctx().options(|o| o.input_options.line_scroll_speed));
            let factor = ZOOM_PER_NOTCH.powf(notches) * f64::from(pinch);
            if factor != 1.0 {
                let p = pos - rect.min;
                self.view.zoom_at(
                    f64::from(p.x) * px_per_point,
                    f64::from(p.y) * px_per_point,
                    factor,
                );
            }
        }
        if response.dragged() {
            let d = response.drag_delta();
            self.view
                .pan_pixels(f64::from(d.x) * px_per_point, f64::from(d.y) * px_per_point);
        }
        if !ui.ctx().egui_wants_keyboard_input() {
            let (reset, zoom_in, zoom_out) = ui.input(|i| {
                (
                    i.key_pressed(egui::Key::R),
                    i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals),
                    i.key_pressed(egui::Key::Minus),
                )
            });
            let (cx, cy) = (
                0.5 * f64::from(self.view.width),
                0.5 * f64::from(self.view.height),
            );
            if zoom_in {
                self.view.zoom_at(cx, cy, ZOOM_PER_KEY);
            }
            if zoom_out {
                self.view.zoom_at(cx, cy, 1.0 / ZOOM_PER_KEY);
            }
            if reset {
                self.reset();
            }
        }
    }

    /// Draws the shown frame, reprojected onto the current view while a newer one renders.
    fn paint_image(&self, ui: &egui::Ui, rect: egui::Rect, px_per_point: f64) {
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, egui::Color32::BLACK);
        let Some(shown) = &self.shown else {
            return;
        };
        let Some(([x0, y0, x1, y1], [u0, v0, u1, v1])) = reproject(&shown.view, &self.view) else {
            return;
        };
        let to_screen = |x: f64, y: f64| {
            rect.min + egui::vec2((x / px_per_point) as f32, (y / px_per_point) as f32)
        };
        painter.image(
            shown.texture.id(),
            egui::Rect::from_min_max(to_screen(x0, y0), to_screen(x1, y1)),
            egui::Rect::from_min_max(
                egui::pos2(u0 as f32, v0 as f32),
                egui::pos2(u1 as f32, v1 as f32),
            ),
            egui::Color32::WHITE,
        );
    }

    fn overlay(&self, ui: &egui::Ui, rect: egui::Rect) {
        let pending = self
            .shown
            .as_ref()
            .is_none_or(|s| s.generation < self.generation);
        let v = &self.view;
        let mut lines = vec![
            format!("re   {}", fmt_significant(v.center_re, 17)),
            format!("im   {}", fmt_significant(v.center_im, 17)),
            format!("zoom {:.3e}", v.zoom),
            format!(
                "iter {}{}",
                self.max_iter,
                if self.auto_iter { " (auto)" } else { "" }
            ),
            format!("size {} × {}", v.width, v.height),
        ];
        if let Some(s) = &self.shown {
            lines.push(format!(
                "time {:.0} ms (iter {})",
                s.elapsed.as_secs_f64() * 1e3,
                s.max_iter
            ));
        }
        egui::Area::new(egui::Id::unique("info_overlay"))
            .fixed_pos(rect.min + egui::vec2(8.0, 8.0))
            .interactable(false)
            .show(ui.ctx(), |ui| {
                egui::Frame::popup(ui.style())
                    .fill(egui::Color32::from_black_alpha(170))
                    .show(ui, |ui| {
                        for line in &lines {
                            ui.monospace(line);
                        }
                        if pending {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                ui.monospace("rendering…");
                            });
                        }
                    });
            });
    }
}

impl eframe::App for MellowApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.receive(ui.ctx());

        egui::Panel::left("controls")
            .resizable(false)
            .default_size(190.0)
            .show(ui, |ui| self.controls(ui));

        egui::CentralPanel::no_frame().show(ui, |ui| {
            let rect = ui.max_rect();
            let response = ui.allocate_rect(rect, egui::Sense::drag());
            let px_per_point = f64::from(ui.pixels_per_point() * self.scale.factor());

            // The render size follows the panel size in (scaled) physical pixels.
            self.view.width = ((f64::from(rect.width()) * px_per_point).round() as u32).max(1);
            self.view.height = ((f64::from(rect.height()) * px_per_point).round() as u32).max(1);

            self.navigate(ui, &response, px_per_point);
            self.request_if_changed();
            self.paint_image(ui, rect, px_per_point);
            self.overlay(ui, rect);
        });
    }
}

/// Where an image rendered for `shown` appears in the pixel coordinates of `current`, clipped to
/// `current`'s bounds: `(destination [x0, y0, x1, y1], texture uv [u0, v0, u1, v1])`. `None` if
/// none of it is visible.
fn reproject(shown: &View, current: &View) -> Option<([f64; 4], [f64; 4])> {
    let upp = current.units_per_pixel();
    let ratio = shown.units_per_pixel() / upp;
    let cx = 0.5 * f64::from(current.width) + (shown.center_re - current.center_re) / upp;
    let cy = 0.5 * f64::from(current.height) - (shown.center_im - current.center_im) / upp;
    let hw = 0.5 * f64::from(shown.width) * ratio;
    let hh = 0.5 * f64::from(shown.height) * ratio;
    let full = [cx - hw, cy - hh, cx + hw, cy + hh];

    let dest = [
        full[0].max(0.0),
        full[1].max(0.0),
        full[2].min(f64::from(current.width)),
        full[3].min(f64::from(current.height)),
    ];
    if dest[0] >= dest[2] || dest[1] >= dest[3] {
        return None;
    }
    let u = |x: f64| (x - full[0]) / (full[2] - full[0]);
    let v = |y: f64| (y - full[1]) / (full[3] - full[1]);
    Some((dest, [u(dest[0]), v(dest[1]), u(dest[2]), v(dest[3])]))
}

/// Formats `x` in fixed notation with `digits` significant digits (for coordinates, where
/// scientific notation would hide how deep the view is).
fn fmt_significant(x: f64, digits: usize) -> String {
    if x == 0.0 || !x.is_finite() {
        return format!("{x}");
    }
    let magnitude = x.abs().log10().floor() as i64;
    let decimals = usize::try_from(digits as i64 - 1 - magnitude).unwrap_or(0);
    format!("{x:.decimals$}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f64; 4], b: [f64; 4]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9)
    }

    #[test]
    fn reproject_identity_is_full_image() {
        let v = View::home(128, 72);
        let (dest, uv) = reproject(&v, &v).expect("visible");
        assert!(close(dest, [0.0, 0.0, 128.0, 72.0]), "{dest:?}");
        assert!(close(uv, [0.0, 0.0, 1.0, 1.0]), "{uv:?}");
    }

    #[test]
    fn reproject_follows_a_pan() {
        let shown = View::home(100, 50);
        let mut current = shown;
        current.pan_pixels(10.0, -5.0);
        let (dest, uv) = reproject(&shown, &current).expect("visible");
        // Content moved right by 10 and up by 5; the left 0..10 strip and the bottom are empty.
        assert!(close(dest, [10.0, 0.0, 100.0, 45.0]), "{dest:?}");
        assert!(close(uv, [0.0, 0.1, 0.9, 1.0]), "{uv:?}");
    }

    #[test]
    fn reproject_zoom_in_shows_the_middle() {
        let shown = View::home(100, 50);
        let mut current = shown;
        current.zoom_at(50.0, 25.0, 2.0);
        let (dest, uv) = reproject(&shown, &current).expect("visible");
        assert!(close(dest, [0.0, 0.0, 100.0, 50.0]), "{dest:?}");
        assert!(close(uv, [0.25, 0.25, 0.75, 0.75]), "{uv:?}");
    }

    #[test]
    fn reproject_zoom_out_shrinks_the_image() {
        let shown = View::home(100, 50);
        let mut current = shown;
        current.zoom_at(50.0, 25.0, 0.5);
        let (dest, uv) = reproject(&shown, &current).expect("visible");
        assert!(close(dest, [25.0, 12.5, 75.0, 37.5]), "{dest:?}");
        assert!(close(uv, [0.0, 0.0, 1.0, 1.0]), "{uv:?}");
    }

    #[test]
    fn reproject_handles_a_resolution_change() {
        // Same region at half resolution (e.g. after switching the scale): fills the view.
        let shown = View::home(64, 36);
        let current = View::home(128, 72);
        let (dest, uv) = reproject(&shown, &current).expect("visible");
        assert!(close(dest, [0.0, 0.0, 128.0, 72.0]), "{dest:?}");
        assert!(close(uv, [0.0, 0.0, 1.0, 1.0]), "{uv:?}");
    }

    #[test]
    fn reproject_off_screen_is_none() {
        let shown = View::home(100, 50);
        let mut current = shown;
        current.pan_pixels(-150.0, 0.0);
        assert!(reproject(&shown, &current).is_none());
    }

    #[test]
    fn fmt_significant_counts_digits() {
        assert_eq!(
            fmt_significant(-0.743_643_887_037_158_7, 17),
            "-0.74364388703715867"
        );
        assert_eq!(fmt_significant(1.5, 3), "1.50");
        assert_eq!(fmt_significant(123.456, 4), "123.5");
        assert_eq!(fmt_significant(12345.0, 3), "12345");
        assert_eq!(fmt_significant(0.0, 17), "0");
    }
}
