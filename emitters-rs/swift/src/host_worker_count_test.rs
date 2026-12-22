use crate::with_host_worker_count;
use radix_codegen_shared::HostWorkerCount;
use std::num::NonZeroU32;

const ENTRY: &str = "static func main() {\n}\n";

#[test]
fn emitted_swift_contains_fixed_worker_literal() {
    let source = with_host_worker_count(
        ENTRY.to_owned(),
        HostWorkerCount::Fixed(NonZeroU32::new(4).unwrap()),
    );
    assert!(source.contains("static var count: Int { 4 }"));
}

#[test]
fn emitted_swift_computes_half_cores_at_runtime_without_count() {
    let source = with_host_worker_count(ENTRY.to_owned(), HostWorkerCount::RuntimeDefault);
    assert!(source.contains("activeProcessorCount / 2"));
    assert!(source.contains("max(1,"));
}
