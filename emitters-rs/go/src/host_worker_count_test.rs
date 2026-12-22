use crate::with_host_worker_count;
use radix_codegen_shared::HostWorkerCount;
use std::num::NonZeroU32;

const ENTRY: &str = "package main\n\nfunc main() {}\n";

#[test]
fn emitted_go_contains_fixed_worker_literal() {
    let source = with_host_worker_count(
        ENTRY.to_owned(),
        HostWorkerCount::Fixed(NonZeroU32::new(4).unwrap()),
    );
    assert!(source.contains("faberGeneratedWorkerCount = 4"));
    assert!(!source.contains("runtime.NumCPU()"));
}

#[test]
fn emitted_go_computes_half_cores_at_runtime_without_count() {
    let source = with_host_worker_count(ENTRY.to_owned(), HostWorkerCount::RuntimeDefault);
    assert!(source.contains("runtime.NumCPU()"));
    assert!(source.contains("return cores / 2"));
    assert!(source.contains("import \"runtime\""));
}
