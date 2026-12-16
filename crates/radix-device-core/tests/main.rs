//! The radix-device-core integration tests, built as one test binary.
//!
//! Each file beside this one is a module of the single `integration` test
//! target (`autotests = false` in Cargo.toml), so the crate is linked once for
//! all of them and their tests run in parallel.

#[allow(dead_code, unused_imports)]
#[path = "../../faber-device-runtime/src/device/span_plan.rs"]
mod span_plan;

#[allow(dead_code)]
#[path = "../../../crates/radix-kir-lower/tests/common/mir_kernel.rs"]
mod mir_kernel;

mod generic_gather_source;
mod lane_row_placement;
mod stencil_source;
mod stop_gate_gated_dispatch;
mod tiled_source;

/// Extract the `+++ faber` section of a corpus case without its `norma:console`
/// import or console print statements, for single-module MIR/KIR lowering tests
/// that do not load Norma libraries.
pub(crate) fn faber_body_without_console(case: &str) -> String {
    let body = case
        .split_once("+++ faber\n")
        .expect("faber section")
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    body.lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            trimmed != "import from \"norma:console\""
                && trimmed != "importa ex \"norma:console\""
                && (trimmed.starts_with('#') || !line.contains("console.out ⇇ "))
        })
        .collect::<Vec<_>>()
        .join("\n")
}
