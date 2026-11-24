//! Package TypeScript fold tests that need only the TypeScript backend.

use std::fs;
use std::num::NonZeroU32;

use radix::module::Output;
use radix::module::codegen::Target;
use radix::module::driver::{Config, HostWorkerCount};

use super::faber_emission_seams;
use super::test_support::test_temp_dir;

#[test]
fn ts_package_emit_declares_worker_count_once_for_a_sibling_kernel() {
    // The entry and a sibling that emits a lane launch both need the worker
    // budget. Folding them into one stream must leave exactly one declaration.
    let dir = test_temp_dir("ts-sibling-kernel-workers");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "ts-sibling-kernel-workers"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/kernels.fab"),
        r#"module kernels

@ kernel
@ public
fn bump<size N>(tensor<f32, [N]> src, mut tensor<f32, [N]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v + 1.0
    }
}
"#,
    )
    .expect("kernels");
    fs::write(
        dir.join("src/main.fab"),
        r#"import from "./kernels"

main {
    const size N = 4
    mut tensor<f32, [size N]> src ← tf32[size N] {}

    for range 0 ‥ N let i {
        src[[i]] ← 0.0
    }

    mut tensor<f32, [size N]> dst ← tf32[size N] {}
    kernels.bump(src, mut dst)
    print dst[[0]]
}
"#,
    )
    .expect("entry");

    let config = Config::default()
        .with_target(Target::HirTypeScript)
        .with_host_worker_count(HostWorkerCount::Fixed(
            NonZeroU32::new(3).expect("positive worker count"),
        ));
    let result = radix::program::emit::compile_package(&config, &dir, &faber_emission_seams());
    assert!(
        result.success(),
        "expected TS package fold to succeed: {:?}",
        result.diagnostics
    );
    let Some(Output::TypeScript(output)) = result.output else {
        panic!("expected TypeScript output");
    };
    let declarations = output
        .code
        .lines()
        .filter(|line| line.contains("faberGeneratedWorkerCount: number ="))
        .count();
    assert_eq!(
        declarations, 1,
        "the folded stream must declare the worker count once: {}",
        output.code
    );
    assert!(
        output
            .code
            .contains("const faberGeneratedWorkerCount: number = 3;"),
        "the configured count must reach the sibling kernel: {}",
        output.code
    );
    assert!(
        output.code.contains("lane_launch.run("),
        "the sibling kernel must emit a lane launch: {}",
        output.code
    );
}
