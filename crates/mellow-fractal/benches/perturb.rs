//! Costs of the deep-zoom path: reference orbits per precision and backend, BLA table builds,
//! and pixel iterations per second for perturbation with `f64` and `FloatExp` deltas, with and
//! without BLA. Run with `cargo bench -p mellow-fractal --bench perturb`.

#![allow(missing_docs, missing_debug_implementations)]

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use mellow_fractal::{
    BlaTable, Delta, Escape, Perturbation, ReferenceOrbit, escape_time_fast, reference,
};
use mellow_math::{
    AstroFloat, BigComplex, BigFloat, DashuFloat, F64Complex, FloatExp, FloatExpComplex,
    precision_for_spacing,
};

/// The seahorse-valley point of the test scenes (its orbit stays bounded for 10⁵ steps).
const P: (&str, &str) = (
    "-0.743643887037158704752191506114774",
    "0.131825904205311970493132056385139",
);

/// Reference orbit of `P` (1000 steps) at the precisions of depth 1e-30, 1e-300 and 1e-1000.
fn reference_orbits(c: &mut Criterion) {
    let mut group = c.benchmark_group("reference_1000_steps");
    group.sample_size(10);
    for bits in [192, 1152, 3520] {
        orbit_bench::<AstroFloat>(&mut group, bits);
        orbit_bench::<DashuFloat>(&mut group, bits);
    }
    group.finish();
}

fn orbit_bench<B: BigFloat>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    bits: u32,
) {
    let c = BigComplex::<B>::parse(P.0, P.1, bits).unwrap();
    group.bench_with_input(BenchmarkId::new(B::NAME, bits), &c, |b, c| {
        b.iter(|| reference(black_box(c), 1000, || false));
    });
}

fn orbit_of(re: &str, im: &str, spacing: &str, max_iter: u32) -> (ReferenceOrbit, FloatExp) {
    let s: FloatExp = spacing.parse().unwrap();
    let c = BigComplex::<AstroFloat>::parse(re, im, precision_for_spacing(s)).unwrap();
    (reference(&c, max_iter, || false).unwrap(), s)
}

/// BLA table for a 10⁵-step orbit, in both delta types.
fn bla_build(c: &mut Criterion) {
    let (orbit, s) = orbit_of(P.0, P.1, "1e-30", 100_000);
    let dc_max = s * FloatExp::from_f64(734.0);
    let mut group = c.benchmark_group("bla_build_100k");
    group.sample_size(10);
    group.bench_function("f64", |b| {
        b.iter(|| BlaTable::<F64Complex>::new(black_box(&orbit), dc_max, s));
    });
    group.bench_function("floatexp", |b| {
        b.iter(|| BlaTable::<FloatExpComplex>::new(black_box(&orbit), dc_max, s));
    });
    group.finish();
}

/// 64 pixels on a diagonal through a 1280×720 view with spacing `s`: offsets from the center.
fn diagonal(s: FloatExp) -> Vec<FloatExpComplex> {
    (0..64)
        .map(|i| {
            let t = f64::from(i) / 63.0 - 0.5;
            FloatExpComplex::new(
                FloatExp::from_f64(t * 1280.0 + 0.5) * s,
                FloatExp::from_f64(t * 720.0 + 0.25) * s,
            )
        })
        .collect()
}

/// Total iterations of a pixel set, for the throughput.
fn iterations(escapes: &[Escape], max_iter: u32) -> u64 {
    escapes
        .iter()
        .map(|e| match e {
            Escape::Escaped { iter, .. } | Escape::Periodic { iter } => u64::from(*iter),
            Escape::Interior => u64::from(max_iter),
        })
        .sum()
}

fn perturb_bench<D: Delta>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &str,
    (orbit, s): &(ReferenceOrbit, FloatExp),
    max_iter: u32,
) {
    let table = BlaTable::<D>::new(orbit, *s * FloatExp::from_f64(734.0), *s);
    let pixels: Vec<D> = diagonal(*s).into_iter().map(D::from_floatexp).collect();
    for (bla, label) in [(None, "plain"), (Some(&table), "bla")] {
        let p = Perturbation {
            reference: D::reference(orbit),
            bla,
            interior: true,
        };
        let run = || -> Vec<Escape> { pixels.iter().map(|&dc| p.pixel(dc, max_iter)).collect() };
        group.throughput(Throughput::Elements(iterations(&run(), max_iter)));
        group.bench_function(BenchmarkId::new(name, label), |b| {
            b.iter(|| black_box(run()))
        });
    }
}

/// Pixel iterations per second (iterations counted as plain steps, so BLA's skips show up as
/// a higher rate).
fn pixels(c: &mut Criterion) {
    let mut group = c.benchmark_group("pixels_64");
    group.sample_size(10);
    // Direct f64 at zoom 1e6 around P (the deepest direct-tier baseline view).
    let s = 3.0 / (1e6 * 720.0);
    let p = (-0.743_643_887_037_158_7, 0.131_825_904_205_311_97);
    let direct: Vec<(f64, f64)> = diagonal(FloatExp::from_f64(s))
        .into_iter()
        .map(|d| (p.0 + d.re.to_f64(), p.1 + d.im.to_f64()))
        .collect();
    let run = || -> Vec<Escape> {
        direct
            .iter()
            .map(|&(re, im)| escape_time_fast(re, im, 10_000, 1e-4 * s))
            .collect()
    };
    group.throughput(Throughput::Elements(iterations(&run(), 10_000)));
    group.bench_function("direct/p_1e6", |b| b.iter(|| black_box(run())));
    // f64 deltas around P at 1e-30 (center reference); FloatExp deltas at c = i, 1e-300.
    let deep_p = orbit_of(P.0, P.1, "4.2e-33", 70_000);
    perturb_bench::<F64Complex>(&mut group, "f64/p_1e-30", &deep_p, 70_000);
    let deep_i = orbit_of("0", "1", "4.2e-303", 2000);
    perturb_bench::<FloatExpComplex>(&mut group, "floatexp/i_1e-300", &deep_i, 2000);
    perturb_bench::<F64Complex>(
        &mut group,
        "f64/i_1e-50",
        &orbit_of("0", "1", "4.2e-53", 1000),
        1000,
    );
    group.finish();
}

criterion_group!(benches, reference_orbits, bla_build, pixels);
criterion_main!(benches);
