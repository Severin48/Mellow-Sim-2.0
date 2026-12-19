//! Per-pixel cost of the direct f64 path: the plain loop versus the checked loop (cardioid/bulb
//! test + Brent cycle detection) on three point sets. Run with `cargo bench -p mellow-fractal`.

#![allow(missing_docs, missing_debug_implementations)]

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use mellow_fractal::{Escape, escape_time, escape_time_fast};

/// A point set with the settings it is iterated with.
struct Set {
    name: &'static str,
    points: Vec<(f64, f64)>,
    max_iter: u32,
    /// Cycle tolerance: 1e-3 of the grid spacing, as the renderer uses.
    cycle_eps: f64,
}

/// `n × n` grid over `[re0, re1] × [im0, im1]`, with its spacing.
fn grid(n: u32, re: (f64, f64), im: (f64, f64)) -> (Vec<(f64, f64)>, f64) {
    let step = (re.1 - re.0) / f64::from(n - 1);
    let points = (0..n)
        .flat_map(|j| {
            (0..n).map(move |i| {
                let t = |k: u32, (a, b): (f64, f64)| a + (b - a) * f64::from(k) / f64::from(n - 1);
                (t(i, re), t(j, im))
            })
        })
        .collect();
    (points, step)
}

fn sets() -> Vec<Set> {
    // Exterior: the outer part of the home view, all points that escape quickly.
    let (home, home_step) = grid(64, (-2.25, 0.75), (-1.5, 1.5));
    let exterior = home
        .iter()
        .copied()
        .filter(|&(re, im)| matches!(escape_time(re, im, 1000), Escape::Escaped { iter, .. } if iter < 50))
        .collect();
    // Interior: the interior points of the home view (cardioid, bulbs and smaller components).
    let interior = home
        .iter()
        .copied()
        .filter(|&(re, im)| escape_time(re, im, 1000) == Escape::Interior)
        .collect();
    // Boundary: seahorse valley at zoom ~1e4, a dense mix of slow escapes and interior.
    let (p_re, p_im) = (-0.743_643_887_037_158_7, 0.131_825_904_205_311_97);
    let half = 1.5e-4;
    let (boundary, boundary_step) =
        grid(32, (p_re - half, p_re + half), (p_im - half, p_im + half));
    vec![
        Set {
            name: "exterior",
            points: exterior,
            max_iter: 1000,
            cycle_eps: 1e-3 * home_step,
        },
        Set {
            name: "interior",
            points: interior,
            max_iter: 1000,
            cycle_eps: 1e-3 * home_step,
        },
        Set {
            name: "boundary",
            points: boundary,
            max_iter: 10_000,
            cycle_eps: 1e-3 * boundary_step,
        },
    ]
}

fn direct(c: &mut Criterion) {
    let mut group = c.benchmark_group("direct_f64");
    for set in sets() {
        group.throughput(Throughput::Elements(set.points.len() as u64));
        group.bench_with_input(BenchmarkId::new("plain", set.name), &set, |b, s| {
            b.iter(|| {
                for &(re, im) in &s.points {
                    black_box(escape_time(black_box(re), black_box(im), s.max_iter));
                }
            });
        });
        group.bench_with_input(BenchmarkId::new("checked", set.name), &set, |b, s| {
            b.iter(|| {
                for &(re, im) in &s.points {
                    black_box(escape_time_fast(
                        black_box(re),
                        black_box(im),
                        s.max_iter,
                        s.cycle_eps,
                    ));
                }
            });
        });
    }
    group.finish();
}

criterion_group!(benches, direct);
criterion_main!(benches);
