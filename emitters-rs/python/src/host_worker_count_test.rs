use crate::with_host_worker_count;
use radix_codegen_shared::HostWorkerCount;
use std::num::NonZeroU32;

#[test]
fn emitted_python_contains_fixed_worker_literal() {
    let source = with_host_worker_count(
        "main()\n".to_owned(),
        HostWorkerCount::Fixed(NonZeroU32::new(4).unwrap()),
    );
    assert!(source.contains("_FABER_WORKER_COUNT = 4"));
}

#[test]
fn emitted_python_computes_half_cores_at_runtime_without_count() {
    let source = with_host_worker_count("main()\n".to_owned(), HostWorkerCount::RuntimeDefault);
    assert!(source.contains("cpu_count()"));
    assert!(source.contains("max(1,"));
}
