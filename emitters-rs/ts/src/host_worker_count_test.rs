use crate::{with_host_worker_count, with_host_worker_count_for};
use radix_codegen_shared::{HostEnvironment, HostWorkerCount};
use std::num::NonZeroU32;

#[test]
fn emitted_typescript_contains_fixed_worker_literal() {
    let source = with_host_worker_count(
        "console.log('ready');\n".to_owned(),
        HostWorkerCount::Fixed(NonZeroU32::new(4).unwrap()),
    );
    assert!(source.contains("faberGeneratedWorkerCount: number = 4"));
    assert!(source.ends_with("console.log('ready');\n"));
}

#[test]
fn emitted_typescript_keeps_the_input_buffer_when_capacity_is_available() {
    let payload = "console.log('ready');\n";
    let mut code = String::with_capacity(4096);
    code.push_str(payload);
    let original_buffer = code.as_ptr();

    let source = with_host_worker_count(code, HostWorkerCount::Fixed(NonZeroU32::new(4).unwrap()));

    assert_eq!(source.as_ptr(), original_buffer);
    assert!(source.ends_with(payload));
}

#[test]
fn emitted_typescript_computes_half_cores_at_runtime_without_count() {
    let source = with_host_worker_count(
        "console.log('ready');\n".to_owned(),
        HostWorkerCount::RuntimeDefault,
    );
    assert!(source.contains("availableParallelism"));
    assert!(source.contains("Math.max(1,"));
    assert!(source.contains("/ 2"));
}

#[test]
fn process_host_for_matches_the_existing_worker_prelude() {
    for count in [
        HostWorkerCount::Fixed(NonZeroU32::new(4).unwrap()),
        HostWorkerCount::RuntimeDefault,
    ] {
        let payload = "console.log('ready');\n".to_owned();
        assert_eq!(
            with_host_worker_count_for(payload.clone(), count, HostEnvironment::Process),
            with_host_worker_count(payload, count),
        );
    }
}

#[test]
fn browser_host_fixed_worker_has_no_node_import() {
    let source = with_host_worker_count_for(
        "console.log('ready');\n".to_owned(),
        HostWorkerCount::Fixed(NonZeroU32::new(4).unwrap()),
        HostEnvironment::Browser,
    );
    assert!(!source.contains("node:"));
    assert!(source.contains("faberGeneratedWorkerCount: number = 4"));
    assert!(source.ends_with("console.log('ready');\n"));
}

#[test]
fn browser_host_runtime_default_reads_navigator_hardware_concurrency() {
    let source = with_host_worker_count_for(
        "console.log('ready');\n".to_owned(),
        HostWorkerCount::RuntimeDefault,
        HostEnvironment::Browser,
    );
    assert!(!source.contains("node:"));
    assert!(!source.contains("availableParallelism"));
    assert!(source.contains("navigator?.hardwareConcurrency"));
    assert!(source.contains("Math.max(1,"));
}
