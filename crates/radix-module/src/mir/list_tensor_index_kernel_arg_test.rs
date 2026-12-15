#![cfg(feature = "private-tests")]
//! A list-indexed tensor element (`banks[0]`) and a local tensor of the same
//! runtime extent are both valid size-generic kernel arguments: the indexed
//! element's own extent resolves through its projection rather than being
//! dropped as an unresolvable carrier.

use crate::driver::{self, AnalyzeRequest, Config, DeviceMode, Session};

const CONCRETE: &str = r#"+++
locale = "en"
+++
@ public
kernel step<size N>(tensor<f32, [N]> src, mut tensor<f32, [N]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v
    }
}

main {
    let size N ← 4
    mut list<tensor<f32, [size N]>> banks ← empty
    let tensor<f32, [size N]> src ← tensor<f32, [size N]> {}
    banks.append(src)
    mut tensor<f32, [size N]> dst ← tensor<f32, [size N]> {}
    step(banks[0], mut dst)
}
"#;

const GENERIC_CALLER: &str = r#"+++
locale = "en"
+++
@ public
kernel step<float F, size N>(tensor<F, [N]> src, mut tensor<F, [N]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v
    }
}

fn run<float R, size N>(list<tensor<R, [size N]>> banks, mut tensor<R, [size N]> dst) → void {
    step(banks[0], mut dst)
}

main {
    let size N ← 4
    mut list<tensor<f32, [size N]>> banks ← empty
    let tensor<f32, [size N]> src ← tensor<f32, [size N]> {}
    banks.append(src)
    mut tensor<f32, [size N]> dst ← tensor<f32, [size N]> {}
    run(banks, mut dst)
}
"#;

fn lower(source: &str) -> Result<String, Vec<crate::mir::MirError>> {
    let session = Session::new(
        Config::default()
            .with_dev_locale_root()
            .with_device_mode(DeviceMode::Eligible),
    );
    let unit = driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
        .unwrap_or_else(|errors| panic!("analysis succeeds: {errors:?}"));
    crate::mir::dump_analyzed_unit(unit.application_view())
}

#[test]
fn list_indexed_tensor_and_local_tensor_reach_a_size_generic_kernel() {
    match lower(CONCRETE) {
        Ok(dump) => assert!(dump.contains("tensor_shape_check"), "{dump}"),
        Err(errors) => panic!("list-indexed kernel argument must lower: {errors:?}"),
    }
}

#[test]
fn list_indexed_tensor_reaches_a_size_generic_kernel_from_a_float_generic_caller() {
    match lower(GENERIC_CALLER) {
        Ok(dump) => assert!(dump.contains("tensor_shape_check"), "{dump}"),
        Err(errors) => panic!("list-indexed kernel argument from a generic caller must lower: {errors:?}"),
    }
}

#[test]
fn generic_caller_corpus_case_passes_mir_validation() {
    let source = include_str!(
        "../../../../corpus/behavior/kernel-launch/a-float-generic-caller-passes-a-list-indexed-element-to-one-size-generic-kernel/main.fab"
    );
    lower(source).unwrap_or_else(|errors| panic!("generic corpus case must lower: {errors:?}"));
}
