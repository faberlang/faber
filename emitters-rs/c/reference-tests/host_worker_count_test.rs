use crate::with_host_worker_count;
use radix_codegen_shared::HostWorkerCount;
use std::num::NonZeroU32;

const ENTRY: &str = "int main(void) { return 0; }\n";

#[test]
fn emitted_c_contains_fixed_worker_literal() {
    let source = with_host_worker_count(
        ENTRY.to_owned(),
        HostWorkerCount::Fixed(NonZeroU32::new(4).unwrap()),
    );
    assert!(source.contains("return 4U"));
    assert!(source.contains("faberGeneratedWorkerCount = faber_generated_worker_count()"));
}

#[test]
fn emitted_c_computes_half_cores_at_runtime_without_count() {
    let source = with_host_worker_count(ENTRY.to_owned(), HostWorkerCount::RuntimeDefault);
    assert!(source.contains("_SC_NPROCESSORS_ONLN"));
    assert!(source.contains("cores / 2"));
    assert!(source.contains(": 1U"));
}

#[test]
fn explicit_workers_replace_the_standalone_default_without_duplicate_definitions() {
    let default = with_host_worker_count(ENTRY.to_owned(), HostWorkerCount::RuntimeDefault);
    let fixed =
        with_host_worker_count(default, HostWorkerCount::Fixed(NonZeroU32::new(3).unwrap()));
    assert_eq!(
        fixed
            .matches("static unsigned int faber_generated_worker_count(void)")
            .count(),
        1
    );
    assert_eq!(
        fixed
            .matches("unsigned int faberGeneratedWorkerCount =")
            .count(),
        1
    );
    assert!(fixed.contains("return 3U"));
    assert!(!fixed.contains("_SC_NPROCESSORS_ONLN"));
}
