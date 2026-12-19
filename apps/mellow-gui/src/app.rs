//! The explorer window: the image in the central panel, controls in a side panel, and an info
//! overlay. Rendering happens on the [`Worker`] thread; this module only handles input and
//! display, so the UI never blocks.

use std::path::PathBuf;
use std::time::Duration;

use eframe::egui;
use mellow_gpu::GpuContext;
use mellow_render::{MaxIter, RenderStats, Scene, View, format_big};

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
/// Scene file the save/load buttons start with.
const DEFAULT_SCENE_PATH: &str = "scenes/user/scene.toml";
/// Significant digits of the center shown in the overlay.
const OVERLAY_DIGITS: usize = 20;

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
    stats: RenderStats,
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
    /// Path in the scene save/load field.
    scene_path: String,
    /// Result of the last save or load, shown under the buttons.
    scene_status: String,
    /// Scene file from the command line, loaded on the first frame.
    pending_scene: Option<String>,
    /// eframe's device, shared for the GPU backend (Phase 3).
    _gpu: Option<GpuContext>,
    /// Adapter name and backend, for the side panel.
    gpu_label: String,
}

impl MellowApp {
    /// Creates the app and starts its render thread. `scene` is a scene file to open on the
    /// first frame.
    pub fn new(cc: &eframe::CreationContext<'_>, scene: Option<String>) -> Self {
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
            scene_path: DEFAULT_SCENE_PATH.to_owned(),
            scene_status: String::new(),
            pending_scene: scene,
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

    /// The current view and iteration setting as a scene.
    fn scene(&self) -> Scene {
        let max_iter = if self.auto_iter {
            MaxIter::Auto
        } else {
            MaxIter::Fixed(self.max_iter)
        };
        Scene::new(self.view.clone(), max_iter)
    }

    /// Writes the current scene to `scene_path`.
    fn save_scene(&mut self) {
        let path = PathBuf::from(self.scene_path.trim());
        self.scene_status = match self.scene().save(&path) {
            Ok(()) => format!("saved {}", path.display()),
            Err(e) => format!("save failed: {e}"),
        };
        log::info!("{}", self.scene_status);
    }

    /// Loads `scene_path`: its region (center and zoom) at the current window size, and its
    /// iteration setting.
    fn load_scene(&mut self) {
        let path = PathBuf::from(self.scene_path.trim());
        self.scene_status = match Scene::load(&path) {
            Ok(scene) => {
                // The zoom fixes the visible height, so the region is the same at any size.
                self.view = View::new(
                    scene.view.center,
                    scene.view.zoom,
                    self.view.width,
                    self.view.height,
                );
                match scene.max_iter {
                    MaxIter::Fixed(n) => {
                        self.auto_iter = false;
                        self.max_iter = n;
                    }
                    MaxIter::Auto => self.auto_iter = true,
                }
                format!("loaded {}", path.display())
            }
            Err(e) => format!("load failed: {e}"),
        };
        log::info!("{}", self.scene_status);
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
            stats,
            elapsed,
        } = result;
        log::debug!(
            "frame {generation}: {}x{}, zoom {:.3}, {}, {max_iter} iter (suggested \
             {suggested_max_iter}), reference {} (period {:?}{}) in {:.0} ms, BLA {} levels \
             in {:.0} ms, total {:.0} ms",
            view.width,
            view.height,
            view.zoom,
            stats.tier,
            stats.reference_len,
            stats.period,
            if stats.reference_reused {
                ", reused"
            } else {
                ""
            },
            stats.reference_time.as_secs_f64() * 1e3,
            stats.bla_levels,
            stats.bla_time.as_secs_f64() * 1e3,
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
            stats,
            elapsed,
        });
    }

    /// Sends a request if the view or the iteration limit changed since the last one.
    fn request_if_changed(&mut self) {
        let wanted = (self.view.clone(), self.max_iter);
        if self.requested.as_ref() == Some(&wanted) {
            return;
        }
        self.generation += 1;
        self.worker.request(RenderRequest {
            generation: self.generation,
            view: self.view.clone(),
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
        ui.label("Scene file");
        ui.text_edit_singleline(&mut self.scene_path);
        ui.horizontal(|ui| {
            if ui.button("Save").clicked() {
                self.save_scene();
            }
            if ui.button("Load").clicked() {
                self.load_scene();
            }
        });
        if !self.scene_status.is_empty() {
            ui.small(&self.scene_status);
        }
        ui.separator();
        ui.small("Scroll: zoom at cursor\nDrag: pan\n+ / −: zoom at center\nR: reset");
        ui.separator();
        ui.small(format!("GPU: {}", self.gpu_label));
        ui.small("Renderer: CPU, 1 thread; direct f64 or perturbation by depth");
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
            format!("re   {}", format_big(&v.center.re, Some(OVERLAY_DIGITS))),
            format!("im   {}", format_big(&v.center.im, Some(OVERLAY_DIGITS))),
            format!("zoom {:.3}", v.zoom),
            format!(
                "iter {}{}",
                self.max_iter,
                if self.auto_iter { " (auto)" } else { "" }
            ),
            format!("size {} × {}", v.width, v.height),
        ];
        if let Some(s) = &self.shown {
            lines.push(format!("tier {}", s.stats.tier.label()));
            if s.stats.tier.is_perturbation() {
                let st = &s.stats;
                let kind = match st.period {
                    Some(p) => format!("nucleus, period {p}"),
                    None if st.reference_escaped => "center, escaped".to_owned(),
                    None => "center".to_owned(),
                };
                lines.push(format!(
                    "ref  {kind}, {} bits, {}",
                    st.precision,
                    if st.reference_reused {
                        "reused".to_owned()
                    } else {
                        format!("{:.0} ms", st.reference_time.as_secs_f64() * 1e3)
                    }
                ));
                lines.push(format!("bla  {} levels", st.bla_levels));
            }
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
            self.view.set_size(
                ((f64::from(rect.width()) * px_per_point).round() as u32).max(1),
                ((f64::from(rect.height()) * px_per_point).round() as u32).max(1),
            );
            if let Some(path) = self.pending_scene.take() {
                // Loaded once the window has its size, so the scene's region fills it.
                self.scene_path = path;
                self.load_scene();
            }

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
///
/// Works at any depth: the center offset is taken in full precision, the scale as a ratio.
fn reproject(shown: &View, current: &View) -> Option<([f64; 4], [f64; 4])> {
    let ratio = (shown.spacing() / current.spacing()).to_f64();
    let (dx, dy) = current.pixel_offset_of(shown);
    let cx = 0.5 * f64::from(current.width) + dx;
    let cy = 0.5 * f64::from(current.height) - dy;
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
        let mut current = shown.clone();
        current.pan_pixels(10.0, -5.0);
        let (dest, uv) = reproject(&shown, &current).expect("visible");
        // Content moved right by 10 and up by 5; the left 0..10 strip and the bottom are empty.
        assert!(close(dest, [10.0, 0.0, 100.0, 45.0]), "{dest:?}");
        assert!(close(uv, [0.0, 0.1, 0.9, 1.0]), "{uv:?}");
    }

    #[test]
    fn reproject_zoom_in_shows_the_middle() {
        let shown = View::home(100, 50);
        let mut current = shown.clone();
        current.zoom_at(50.0, 25.0, 2.0);
        let (dest, uv) = reproject(&shown, &current).expect("visible");
        assert!(close(dest, [0.0, 0.0, 100.0, 50.0]), "{dest:?}");
        assert!(close(uv, [0.25, 0.25, 0.75, 0.75]), "{uv:?}");
    }

    #[test]
    fn reproject_zoom_out_shrinks_the_image() {
        let shown = View::home(100, 50);
        let mut current = shown.clone();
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
    fn reproject_works_at_depth() {
        let zoom: mellow_math::FloatExp = "1e600".parse().unwrap();
        let center = mellow_math::BigComplex::parse("0", "1", 64).unwrap();
        let shown = View::new(center, zoom, 100, 50);
        let mut current = shown.clone();
        current.pan_pixels(10.0, -5.0);
        let (dest, _) = reproject(&shown, &current).expect("visible");
        assert!(close(dest, [10.0, 0.0, 100.0, 45.0]), "{dest:?}");
        current.zoom_at(50.0, 25.0, 2.0);
        assert!(reproject(&shown, &current).is_some());
    }

    #[test]
    fn scene_save_and_load_keep_the_region() {
        let dir = std::env::temp_dir().join(format!("mellow-gui-{}", std::process::id()));
        let path = dir.join("s.toml");
        let mut view = View::home(64, 36);
        view.zoom_at(10.0, 5.0, 1e30);
        let scene = Scene::new(view.clone(), MaxIter::Fixed(321));
        scene.save(&path).unwrap();
        let loaded = Scene::load(&path).unwrap();
        // Loaded into a window of another size, the region stays the same.
        let resized = View::new(loaded.view.center, loaded.view.zoom, 128, 72);
        let (dest, _) = reproject(&view, &resized).expect("visible");
        assert!(close(dest, [0.0, 0.0, 128.0, 72.0]), "{dest:?}");
        assert_eq!(loaded.max_iter, MaxIter::Fixed(321));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn reproject_off_screen_is_none() {
        let shown = View::home(100, 50);
        let mut current = shown.clone();
        current.pan_pixels(-150.0, 0.0);
        assert!(reproject(&shown, &current).is_none());
    }
}
