//! BigFloat backend comparison (decision D9): the Mandelbrot step `z ← z² + c` at several
//! precisions, and decimal parsing of a 1000-digit number.
//! Run with `cargo bench -p mellow-math --bench bigfloat`.

#![allow(missing_docs, missing_debug_implementations)]

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use mellow_math::{AstroFloat, BigComplex, BigFloat, DashuFloat};

/// Orbit steps per measured iteration.
const STEPS: u64 = 1000;
const PRECISIONS: [u32; 6] = [128, 512, 1024, 2048, 3392, 4096];

/// A point inside the main cardioid (the orbit stays bounded), with enough digits to fill
/// every mantissa bit after a few steps.
const C_RE: &str = "-0.4999999999999999999999999999999999123456789012345678901234567890123";
const C_IM: &str = "0.50000000000000000000000000000000004567890123456789012345678901234567";

fn steps<B: BigFloat>(c: &BigComplex<B>, bits: u32) -> BigComplex<B> {
    let mut z = BigComplex::zero(bits);
    for _ in 0..STEPS {
        z = z.sqr_add(c);
    }
    z
}

fn bench_step<B: BigFloat>(cr: &mut Criterion) {
    let mut g = cr.benchmark_group(format!("step/{}", B::NAME));
    g.throughput(Throughput::Elements(STEPS));
    for bits in PRECISIONS {
        let c = BigComplex::<B>::parse(C_RE, C_IM, bits).unwrap();
        g.bench_with_input(BenchmarkId::from_parameter(bits), &bits, |b, &bits| {
            b.iter(|| black_box(steps(black_box(&c), bits)));
        });
    }
    g.finish();
}

fn bench_parse<B: BigFloat>(cr: &mut Criterion) {
    // 1000 significant digits need about 3322 bits.
    let digits: String = (0..1000)
        .map(|i| char::from(b'0' + (i * 7 % 10) as u8))
        .collect();
    let s = format!("-0.{digits}e-5");
    cr.bench_function(&format!("parse1000/{}", B::NAME), |b| {
        b.iter(|| black_box(B::parse(black_box(&s), 3392).unwrap()));
    });
}

fn all(cr: &mut Criterion) {
    bench_step::<AstroFloat>(cr);
    bench_step::<DashuFloat>(cr);
    bench_parse::<AstroFloat>(cr);
    bench_parse::<DashuFloat>(cr);
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(3));
    targets = all
}
criterion_main!(benches);
