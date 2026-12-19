//! Automatic iteration limit from the statistics of the previous frame (architecture §3.6).
//!
//! The rule looks only at pixels that are not proven interior. It raises the limit while many
//! of them ran out of iterations *and* escapes still happen in the upper half of the range (so
//! more iterations would change the image), or when nothing escaped at all (deep views start
//! with every pixel beyond the minimum limit). It lowers the limit when even the slowest escapes
//! finish far below it. The two conditions leave a wide gap between them, so the value settles
//! instead of oscillating.
//!
//! A view that is entirely unproven interior (perturbation has no interior checks yet) keeps
//! raising up to [`AUTO_MAX_ITER_MAX`].

use crate::field::Field;

/// Smallest limit the rule suggests.
pub const AUTO_MAX_ITER_MIN: u32 = 256;
/// Largest limit the rule suggests.
pub const AUTO_MAX_ITER_MAX: u32 = 100_000_000;

/// Raise when more than this fraction of the non-periodic pixels hit the limit…
const RAISE_UNRESOLVED_FRACTION: f64 = 0.005;
/// …and more than this fraction escaped in the upper half of the range.
const RAISE_TAIL_FRACTION: f64 = 0.002;
/// Factor applied when raising.
const RAISE_FACTOR: u32 = 2;
/// Percentile of the escape indices that stands for "the slowest escapes".
const SLOW_PERCENTILE: f64 = 0.999;
/// Lower when that percentile times this factor is still below the limit…
const LOWER_WHEN_BELOW: u32 = 8;
/// …to that percentile times this factor.
const LOWER_TO: u32 = 4;

/// Suggests the iteration limit for the next frame of a similar view, given the `field` that
/// was rendered with `field.max_iter`. Returns `field.max_iter` (clamped to
/// [`AUTO_MAX_ITER_MIN`]..=[`AUTO_MAX_ITER_MAX`]) when no change is needed.
#[must_use]
pub fn suggest_max_iter(field: &Field) -> u32 {
    let current = field.max_iter.clamp(AUTO_MAX_ITER_MIN, AUTO_MAX_ITER_MAX);
    let mut escaped: Vec<u32> = field
        .iter
        .iter()
        .copied()
        .filter(|&n| n != Field::PERIODIC && n != Field::UNRESOLVED)
        .collect();
    let unresolved = field
        .iter
        .iter()
        .filter(|&&n| n == Field::UNRESOLVED)
        .count();
    let candidates = escaped.len() + unresolved;
    if candidates == 0 {
        // Everything is proven interior: the limit does not matter.
        return current;
    }
    #[allow(clippy::cast_precision_loss)] // fractions of pixel counts
    let frac = |count: usize| count as f64 / candidates as f64;

    let half = field.max_iter / 2;
    let tail = escaped.iter().filter(|&&n| n > half).count();
    let nothing_escaped = escaped.is_empty();
    if nothing_escaped
        || frac(unresolved) > RAISE_UNRESOLVED_FRACTION && frac(tail) > RAISE_TAIL_FRACTION
    {
        return current.saturating_mul(RAISE_FACTOR).min(AUTO_MAX_ITER_MAX);
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )] // an index into `escaped`, within bounds by construction
    let k = ((escaped.len() - 1) as f64 * SLOW_PERCENTILE).round() as usize;
    let (_, &mut slow, _) = escaped.select_nth_unstable(k);
    if slow.saturating_mul(LOWER_WHEN_BELOW) < current {
        return slow
            .saturating_mul(LOWER_TO)
            .clamp(AUTO_MAX_ITER_MIN, AUTO_MAX_ITER_MAX);
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{RenderOptions, render_cpu_cancellable};
    use crate::view::View;

    /// A 1-row field from per-pixel classes.
    fn field(max_iter: u32, iter: Vec<u32>) -> Field {
        let width = u32::try_from(iter.len()).unwrap();
        Field {
            width,
            height: 1,
            max_iter,
            mu: vec![0.0; iter.len()],
            iter,
            stats: crate::field::RenderStats::default(),
        }
    }

    #[test]
    fn all_periodic_keeps_the_limit() {
        assert_eq!(
            suggest_max_iter(&field(1000, vec![Field::PERIODIC; 50])),
            1000
        );
    }

    #[test]
    fn many_unresolved_with_a_live_tail_doubles() {
        // 10% unresolved, 5% escaped in the upper half.
        let mut iter = vec![10; 850];
        iter.extend([900; 50]);
        iter.extend([Field::UNRESOLVED; 100]);
        assert_eq!(suggest_max_iter(&field(1000, iter)), 2000);
    }

    #[test]
    fn nothing_escaped_raises() {
        let mut iter = vec![Field::UNRESOLVED; 100];
        assert_eq!(suggest_max_iter(&field(256, iter.clone())), 512);
        iter.extend([Field::PERIODIC; 1000]);
        assert_eq!(suggest_max_iter(&field(256, iter)), 512);
    }

    #[test]
    fn unresolved_without_a_tail_does_not_raise() {
        // The escapes all finish early: the unresolved pixels are probably interior.
        let mut iter = vec![300; 900];
        iter.extend([Field::UNRESOLVED; 100]);
        assert_eq!(suggest_max_iter(&field(1000, iter)), 1000);
    }

    #[test]
    fn fast_escapes_lower_the_limit() {
        // Slowest escapes around 100 at a limit of 100 000: lower to 4 × 100.
        let iter: Vec<u32> = (1..=1000).map(|i| i % 100 + 1).collect();
        assert_eq!(suggest_max_iter(&field(100_000, iter)), 400);
    }

    #[test]
    fn suggestions_are_clamped() {
        let iter = vec![2; 100];
        assert_eq!(suggest_max_iter(&field(100_000, iter)), AUTO_MAX_ITER_MIN);
        let mut iter = vec![AUTO_MAX_ITER_MAX - 1; 100];
        iter.extend([Field::UNRESOLVED; 100]);
        assert_eq!(
            suggest_max_iter(&field(AUTO_MAX_ITER_MAX, iter)),
            AUTO_MAX_ITER_MAX
        );
    }

    #[test]
    fn a_lowered_limit_is_stable() {
        // After lowering to 4 × the slow percentile, the next frame must not raise again.
        let iter: Vec<u32> = (1..=1000).map(|i| i % 100 + 1).collect();
        let lowered = suggest_max_iter(&field(100_000, iter.clone()));
        assert_eq!(suggest_max_iter(&field(lowered, iter)), lowered);
    }

    #[test]
    fn converges_on_a_real_view() {
        // Seahorse valley at zoom 1e6: start low and follow the suggestions.
        let view = View::from_f64(
            -0.743_643_887_037_158_7,
            0.131_825_904_205_311_97,
            1e6,
            96,
            54,
        );
        let mut max_iter = AUTO_MAX_ITER_MIN;
        let mut history = vec![max_iter];
        for _ in 0..12 {
            let f = render_cpu_cancellable(&view, max_iter, RenderOptions::default(), || false)
                .expect("not cancelled");
            let next = suggest_max_iter(&f);
            if next == max_iter {
                break;
            }
            max_iter = next;
            history.push(max_iter);
        }
        let f = render_cpu_cancellable(&view, max_iter, RenderOptions::default(), || false)
            .expect("not cancelled");
        assert_eq!(
            suggest_max_iter(&f),
            max_iter,
            "no fixed point: {history:?}"
        );
        assert!(max_iter > AUTO_MAX_ITER_MIN, "{history:?}");
    }
}
