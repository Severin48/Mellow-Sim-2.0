//! Every scene in `scenes/test/` must match BigFloat ground truth (Phase 2 conventions) with the
//! tier its depth calls for, and with both delta types where both apply: with the default
//! options (nucleus reference, BLA, interior checks), and with the plain P2.3 setup (center
//! reference, no BLA, no interior checks).
//!
//! Only the default sample pixels are rendered ([`render_pixels`]), so the scenes are tested at
//! their full size and pixel spacing for the cost of 145 pixels.

use std::path::{Path, PathBuf};

use mellow_fractal::ground_truth::{compare, default_sample_pixels, truth_samples};
use mellow_math::FloatExp;
use mellow_render::{
    DIRECT_MIN_SPACING, F64_DELTA_MIN_SPACING, MaxIter, ReferenceMode, RenderOptions, Scene, Tier,
    render_pixels,
};

fn scene_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes/test")
}

fn scenes() -> Vec<(String, Scene)> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(scene_dir())
        .expect("scenes/test exists")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .collect();
    paths.sort();
    paths
        .into_iter()
        .map(|p| {
            let name = p.file_stem().unwrap().to_string_lossy().into_owned();
            let scene = Scene::load(&p).unwrap_or_else(|e| panic!("{name}: {e}"));
            (name, scene)
        })
        .collect()
}

/// The tiers to check for a scene: its own, plus the other delta type where it applies (f64
/// deltas down to 1e-3 × their threshold, to show the margin below the switch).
fn tiers_for(spacing: FloatExp) -> Vec<Tier> {
    let own = Tier::for_spacing(spacing);
    if !own.is_perturbation() {
        return vec![own];
    }
    let mut tiers = vec![Tier::PerturbFloatExp];
    if spacing > FloatExp::from_f64(F64_DELTA_MIN_SPACING * 1e-3) {
        tiers.push(Tier::PerturbF64);
    }
    tiers
}

#[test]
fn test_scenes_match_ground_truth() {
    let scenes = scenes();
    assert!(scenes.len() >= 8, "expected the P2.3 test scenes");
    let mut seen = Vec::new();
    for (name, scene) in scenes {
        let view = &scene.view;
        let MaxIter::Fixed(max_iter) = scene.max_iter else {
            panic!("{name}: test scenes need a fixed max_iter");
        };
        let pixels = default_sample_pixels(view.width, view.height);
        let truth = truth_samples(
            &view.center,
            view.spacing(),
            (view.width, view.height),
            &pixels,
            max_iter,
        );
        assert!(
            truth.iter().any(|t| !t.escape.is_interior()),
            "{name}: nothing escapes, a weak test"
        );
        let plain = RenderOptions {
            reference: ReferenceMode::Center,
            bla: false,
            interior: false,
            ..RenderOptions::default()
        };
        for tier in tiers_for(view.spacing()) {
            let setups: &[(&str, RenderOptions)] = if tier.is_perturbation() {
                &[("default", RenderOptions::default()), ("plain", plain)]
            } else {
                &[("default", RenderOptions::default())]
            };
            for &(setup, options) in setups {
                let options = RenderOptions {
                    tier: Some(tier),
                    ..options
                };
                let (escapes, stats) = render_pixels(view, max_iter, options, &pixels);
                let report = compare(&truth, &escapes);
                eprintln!(
                    "{name} [{tier}, {setup}]: {}/{} agree, {} unstable, max |Δμ| {:.2e}, \
                     reference {} ({} bits, period {:?}), BLA levels {}",
                    report.agreeing,
                    report.samples - report.unstable,
                    report.unstable,
                    report.max_mu_diff,
                    stats.reference_len,
                    stats.precision,
                    stats.period,
                    stats.bla_levels,
                );
                assert!(report.passes(), "{name} [{tier}, {setup}]: {report:?}");
            }
            seen.push(tier);
        }
    }
    // The set covers every tier, and FloatExp around the f64 boundary.
    for tier in Tier::ALL {
        assert!(seen.contains(&tier), "no scene tests {tier}");
    }
    const { assert!(DIRECT_MIN_SPACING > F64_DELTA_MIN_SPACING) };
}

/// The scene files round-trip through `Scene::to_toml` without moving the view.
#[test]
fn test_scenes_round_trip() {
    for (name, scene) in scenes() {
        let back = Scene::from_toml(&scene.to_toml()).unwrap();
        let (dx, dy) = scene.view.pixel_offset_of(&back.view);
        assert!(dx.abs() < 1e-9 && dy.abs() < 1e-9, "{name}: {dx} {dy}");
        assert_eq!(back.max_iter, scene.max_iter, "{name}");
    }
}

/// Survey for tuning `DIRECT_MIN_SPACING`: direct f64 versus ground truth around the seahorse
/// point P at increasing depth (1280×720 views, default samples). Run with
/// `cargo test --release -p mellow-render --test scenes_ground_truth tier_survey -- --ignored --nocapture`.
#[test]
#[ignore = "survey, run on demand in release"]
fn tier_survey() {
    use mellow_math::BigComplex;
    use mellow_render::View;
    let (re, im) = (
        "-0.743643887037158704752191506114774",
        "0.131825904205311970493132056385139",
    );
    for zoom in [
        "1e2", "1e3", "1e4", "1e5", "1e6", "1e7", "1e8", "1e9", "1e10",
    ] {
        let zoom: FloatExp = zoom.parse().unwrap();
        let probe = View::new(BigComplex::zero(64), zoom, 1280, 720);
        let center = BigComplex::parse(re, im, probe.precision()).unwrap();
        let view = View::new(center, zoom, 1280, 720);
        let max_iter = 20_000;
        let pixels = default_sample_pixels(view.width, view.height);
        let truth = truth_samples(
            &view.center,
            view.spacing(),
            (view.width, view.height),
            &pixels,
            max_iter,
        );
        for tier in [Tier::Direct, Tier::PerturbF64] {
            let options = RenderOptions {
                tier: Some(tier),
                ..RenderOptions::default()
            };
            let t = std::time::Instant::now();
            let (escapes, _) = render_pixels(&view, max_iter, options, &pixels);
            let r = compare(&truth, &escapes);
            eprintln!(
                "zoom {zoom} spacing {:.1e} [{tier}]: {}/{} agree, {} unstable, max |Δμ| {:.2e}, {:.0} ms",
                view.units_per_pixel(),
                r.agreeing,
                r.samples - r.unstable,
                r.unstable,
                r.max_mu_diff,
                t.elapsed().as_secs_f64() * 1e3,
            );
        }
    }
}
