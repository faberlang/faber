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
