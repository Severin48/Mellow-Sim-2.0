//! Background render worker: the seed of the render coordinator (architecture §4.3).
//!
//! The GUI thread sends [`RenderRequest`]s and never blocks. The worker drains its queue so only
//! the newest request runs, abandons a render as soon as a newer request arrives, and sends each
//! finished frame back as a [`RenderResult`]. It keeps a [`RenderCache`], so the reference orbit
//! and BLA table carry over between nearby views (zooming, panning, a higher iteration limit).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use mellow_render::{
    CosinePalette, RenderCache, RenderOptions, RenderStats, View, colorize, render_cpu_cached,
    suggest_max_iter,
};

/// One frame to render.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderRequest {
    /// Increases with every request; a result carries the generation it was rendered for.
    pub generation: u64,
    /// The region and image size to render.
    pub view: View,
    /// Iteration limit.
    pub max_iter: u32,
}

/// A finished frame.
#[derive(Debug, Clone)]
pub struct RenderResult {
    /// Generation of the request this frame answers.
    pub generation: u64,
    /// The view that was rendered (also gives the image size).
    pub view: View,
    /// Iteration limit used.
    pub max_iter: u32,
    /// Iteration limit [`suggest_max_iter`] proposes for the next frame of a similar view.
    pub suggested_max_iter: u32,
    /// Tightly packed RGBA8 rows, top row first.
    pub rgba: Vec<u8>,
    /// Tier and reference orbit used.
    pub stats: RenderStats,
    /// Wall time spent on the reference orbit, iterating and coloring.
    pub elapsed: Duration,
}

/// Handle to the render thread. Dropping it cancels the current render and joins the thread.
#[derive(Debug)]
pub struct Worker {
    requests: Option<Sender<RenderRequest>>,
    results: Receiver<RenderResult>,
    /// Generation of the newest request; renders of older generations stop early.
    latest: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    /// Starts the render thread. `notify` runs after each finished frame (the GUI passes
    /// `request_repaint`, so a result shows up without waiting for input).
    pub fn spawn(notify: impl Fn() + Send + 'static) -> Self {
        let (req_tx, req_rx) = mpsc::channel();
        let (res_tx, res_rx) = mpsc::channel();
        let latest = Arc::new(AtomicU64::new(0));
        let thread_latest = Arc::clone(&latest);
        let thread = thread::Builder::new()
            .name("mellow-render".into())
            .spawn(move || run(&req_rx, &res_tx, &thread_latest, &notify))
            .expect("spawning the render thread");
        Self {
            requests: Some(req_tx),
            results: res_rx,
            latest,
            thread: Some(thread),
        }
    }

    /// Queues a request. Any older request still queued or rendering is superseded.
    pub fn request(&self, request: RenderRequest) {
        self.latest.fetch_max(request.generation, Ordering::Relaxed);
        if let Some(tx) = &self.requests {
            // Fails only if the thread died (it logs its own panic); nothing more to do here.
            let _ = tx.send(request);
        }
    }

    /// The newest finished frame, if any arrived since the last call.
    pub fn poll(&self) -> Option<RenderResult> {
        self.results.try_iter().last()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Cancel the running render, then close the queue so the thread's loop ends.
        self.latest.store(u64::MAX, Ordering::Relaxed);
        self.requests = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The worker loop: runs until the request sender is dropped.
fn run(
    requests: &Receiver<RenderRequest>,
    results: &Sender<RenderResult>,
    latest: &AtomicU64,
    notify: &dyn Fn(),
) {
    let mut cache = RenderCache::new();
    while let Ok(first) = requests.recv() {
        // Drain the queue: only the newest request is worth rendering.
        let request = requests.try_iter().last().unwrap_or(first);
        if let Some(result) = render(request, latest, &mut cache) {
            if results.send(result).is_err() {
                return;
            }
            notify();
        }
    }
}

/// Renders one request with the reference kept in `cache`, or returns `None` if a newer
/// request superseded it on the way.
fn render(
    request: RenderRequest,
    latest: &AtomicU64,
    cache: &mut RenderCache,
) -> Option<RenderResult> {
    let start = Instant::now();
    let superseded = || latest.load(Ordering::Relaxed) != request.generation;
    let field = render_cpu_cached(
        &request.view,
        request.max_iter,
        RenderOptions::default(),
        cache,
        superseded,
    )?;
    let rgba = colorize(&field, &CosinePalette::DEFAULT);
    Some(RenderResult {
        generation: request.generation,
        suggested_max_iter: suggest_max_iter(&field),
        rgba,
        stats: field.stats,
        view: request.view,
        max_iter: request.max_iter,
        elapsed: start.elapsed(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(generation: u64, width: u32, height: u32) -> RenderRequest {
        RenderRequest {
            generation,
            view: View::home(width, height),
            max_iter: 100,
        }
    }

    /// Waits for the next result (the worker runs on its own thread).
    fn wait(worker: &Worker) -> RenderResult {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(r) = worker.poll() {
                return r;
            }
            assert!(Instant::now() < deadline, "no result from the worker");
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn renders_a_request_and_notifies() {
        let notified = Arc::new(AtomicU64::new(0));
        let n = Arc::clone(&notified);
        let worker = Worker::spawn(move || {
            n.fetch_add(1, Ordering::Relaxed);
        });
        worker.request(request(1, 16, 9));
        let result = wait(&worker);
        assert_eq!(result.generation, 1);
        assert_eq!(result.view, View::home(16, 9));
        assert_eq!(result.stats.tier, mellow_render::Tier::Direct);
        assert_eq!(result.rgba.len(), 16 * 9 * 4);
        assert!(result.suggested_max_iter >= mellow_render::AUTO_MAX_ITER_MIN);
        assert_eq!(notified.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn superseded_requests_are_not_rendered() {
        let worker = Worker::spawn(|| {});
        // A large first frame keeps the worker busy while the others queue up behind it.
        worker.request(request(1, 2000, 2000));
        worker.request(request(2, 32, 18));
        worker.request(request(3, 16, 9));
        let result = wait(&worker);
        assert_eq!(result.generation, 3, "only the newest frame should arrive");
        assert_eq!(result.rgba.len(), 16 * 9 * 4);
        thread::sleep(Duration::from_millis(50));
        assert!(worker.poll().is_none());
    }

    #[test]
    fn render_stops_once_superseded() {
        let latest = AtomicU64::new(2);
        let mut cache = RenderCache::new();
        assert!(render(request(1, 64, 64), &latest, &mut cache).is_none());
        latest.store(1, Ordering::Relaxed);
        assert!(render(request(1, 64, 64), &latest, &mut cache).is_some());
    }

    #[test]
    fn nearby_deep_frames_reuse_the_reference() {
        let latest = AtomicU64::new(1);
        let mut cache = RenderCache::new();
        let zoom: mellow_math::FloatExp = "1e300".parse().unwrap();
        let center = mellow_math::BigComplex::parse("0", "1", 64).unwrap();
        let mut view = View::new(center, zoom, 16, 9);
        let req = |view: &View, generation| RenderRequest {
            generation,
            view: view.clone(),
            max_iter: 2000,
        };
        let first = render(req(&view, 1), &latest, &mut cache).unwrap();
        assert!(!first.stats.reference_reused);
        view.zoom_at(8.0, 4.5, 4.0);
        latest.store(2, Ordering::Relaxed);
        let second = render(req(&view, 2), &latest, &mut cache).unwrap();
        assert!(second.stats.reference_reused);
        assert!(second.stats.bla_levels > 0);
    }

    #[test]
    fn drop_joins_a_busy_worker_quickly() {
        let worker = Worker::spawn(|| {});
        // At 1e6 iterations this would take minutes if the render were not cancelled.
        worker.request(RenderRequest {
            generation: 1,
            view: View::home(400, 400),
            max_iter: 1_000_000,
        });
        thread::sleep(Duration::from_millis(20));
        let start = Instant::now();
        drop(worker);
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn deep_requests_render_by_perturbation() {
        let worker = Worker::spawn(|| {});
        let zoom: mellow_math::FloatExp = "1e400".parse().unwrap();
        let center = mellow_math::BigComplex::parse("0", "1", 64).unwrap();
        worker.request(RenderRequest {
            generation: 1,
            view: View::new(center, zoom, 8, 6),
            max_iter: 2000,
        });
        let result = wait(&worker);
        assert_eq!(result.stats.tier, mellow_render::Tier::PerturbFloatExp);
        assert_eq!(result.stats.reference_len, 2001);
    }

    #[test]
    fn drop_cancels_a_long_reference_orbit() {
        let worker = Worker::spawn(|| {});
        // c = 0 never escapes: the reference alone would take minutes at 1e9 iterations.
        let zoom: mellow_math::FloatExp = "1e100".parse().unwrap();
        let center = mellow_math::BigComplex::parse("0", "0", 64).unwrap();
        worker.request(RenderRequest {
            generation: 1,
            view: View::new(center, zoom, 8, 6),
            max_iter: 1_000_000_000,
        });
        thread::sleep(Duration::from_millis(20));
        let start = Instant::now();
        drop(worker);
        assert!(start.elapsed() < Duration::from_secs(5));
    }
}
