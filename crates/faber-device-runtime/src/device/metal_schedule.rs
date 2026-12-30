//! Explicit, process-local experimental Metal producer schedule registration.
//! Registration does not alter dispatch unless the runtime proves the launch contract.
use std::sync::OnceLock;

/// An opted-in Metal schedule with one workgroup per output row.
/// The producer and fused callbacks define different buffer ABIs and row counts.
#[derive(Clone)]
pub struct ProducerPlan {
    pub source: String,
    pub rows: u32,
    pub start_step: u32,
    pub max_start: u32,
    pub max_terms: u32,
    pub prefix_max: u8,
}

pub type ProducerCallback = fn(&radix_kir::Program, &[Vec<u64>]) -> Option<ProducerPlan>;
pub type FusedCallback =
    fn(&radix_kir::Program, &[Vec<u64>], &radix_kir::Program, &[Vec<u64>]) -> Option<ProducerPlan>;
static CALLBACK: OnceLock<ProducerCallback> = OnceLock::new();
static FUSED_CALLBACK: OnceLock<FusedCallback> = OnceLock::new();

/// Install one process-local opt-in provider. A second registration is refused.
///
/// # Safety
/// Every returned producer must use the specified ABI, preserve the source
/// kernel's effects under its declared bounds, and never write the table or
/// prefix buffers, including through any alias.
pub unsafe fn register(callback: ProducerCallback) -> Result<(), ProducerCallback> {
    CALLBACK.set(callback)
}

/// Install an opt-in fused producer and combine provider.
///
/// # Safety
/// Each returned plan must preserve both kernels' effects under its declared
/// runtime preflight and use the standalone `scheduled_fused` ABI with table,
/// prefix, output and last-tile scratch buffers at slots 0 through 3. One
/// dispatch must produce the complete output and preserve the final producer
/// tile in scratch. It must never write either input buffer, including through
/// aliases; writes must stay within the output and scratch bounds.
pub unsafe fn register_fused(callback: FusedCallback) -> Result<(), FusedCallback> {
    FUSED_CALLBACK.set(callback)
}

pub fn enabled() -> bool {
    CALLBACK.get().is_some()
}

pub fn fused_enabled() -> bool {
    FUSED_CALLBACK.get().is_some()
}

pub(super) fn fused_candidate(
    producer: &radix_kir::Program,
    producer_shapes: &[Vec<u64>],
    combine: &radix_kir::Program,
    combine_shapes: &[Vec<u64>],
) -> Option<ProducerPlan> {
    FUSED_CALLBACK
        .get()
        .and_then(|callback| callback(producer, producer_shapes, combine, combine_shapes))
}

pub(super) fn candidate(program: &radix_kir::Program, shapes: &[Vec<u64>]) -> Option<ProducerPlan> {
    CALLBACK
        .get()
        .and_then(|callback| callback(program, shapes))
}

/// The producer binds three whole physical buffers and one distinct fault
/// arena. Forwarded tokens cannot be passed unchanged to the device session.
pub(super) fn valid_resources(
    bound: [u64; 3],
    physical: [u64; 3],
    fault: u64,
    output_bytes: u64,
    lanes: u64,
) -> bool {
    if bound != physical || lanes.checked_mul(4) != Some(output_bytes) {
        return false;
    }
    let ids = [physical[0], physical[1], physical[2], fault];
    (0..ids.len()).all(|i| (i + 1..ids.len()).all(|j| ids[i] != ids[j]))
}

/// Check the numeric part of the producer contract; the caller checks buffer
/// identity, provenance and byte ranges separately.
pub(super) fn admits(
    plan: &ProducerPlan,
    start: u32,
    lanes: u64,
    min: i32,
    max: i32,
    prefix_max: u8,
) -> bool {
    if plan.rows == 0
        || plan.start_step == 0
        || plan.max_terms == 0
        || start > plan.max_start
        || start % plan.start_step != 0
        || lanes == 0
        || lanes % u64::from(plan.rows) != 0
        || lanes / u64::from(plan.rows) > 256
        || prefix_max > plan.prefix_max
    {
        return false;
    }
    let magnitude = i64::from(min).abs().max(i64::from(max).abs());
    magnitude
        .checked_mul(i64::from(plan.max_terms))
        .is_some_and(|n| n <= i64::from(i32::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn plan() -> ProducerPlan {
        ProducerPlan {
            source: String::new(),
            rows: 4,
            start_step: 2,
            max_start: 8,
            max_terms: 21,
            prefix_max: 7,
        }
    }
    #[test]
    fn admission_checks_overflow_bounds_and_alignment() {
        let p = plan();
        assert!(admits(&p, 8, 4 * 254, -79_000_000, 79_000_000, 7));
        assert!(!admits(&p, 9, 4 * 254, 0, 1, 7));
        assert!(!admits(&p, 3, 4 * 254, 0, 1, 7));
        assert!(!admits(&p, 0, 4 * 257, 0, 1, 7));
        assert!(!admits(&p, 0, 4 * 254, i32::MIN, 0, 7));
        assert!(!admits(&p, 0, 4 * 254, 0, 1, 8));
    }
    #[test]
    fn resources_reject_forwarded_alias_and_partial_output() {
        assert!(valid_resources([1, 2, 3], [1, 2, 3], 4, 1016, 254));
        assert!(!valid_resources([1, 2, 3], [5, 2, 3], 4, 1016, 254));
        assert!(!valid_resources([1, 2, 3], [1, 2, 3], 2, 1016, 254));
        assert!(!valid_resources([1, 2, 3], [1, 2, 3], 4, 1020, 254));
        assert!(!valid_resources([1, 2, 3], [1, 2, 3], 4, 0, u64::MAX));
    }
}
