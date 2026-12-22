//! prior work, unit 7: the rank-1 tensor bracket range (`t[1 ‥ 4]`)
//! lowers to the `TensorSliceNd` collection op and runs on the MIR runner.

use crate::codegen::Target;
use crate::driver::AnalyzedModule;
use crate::driver::{Config, Session};
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};
use crate::mir::{KernelLowering, MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_mir::dump::dump_program;

/// Corpus-style English source: the TOML head selects the code locale.
fn english(source: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{source}")
}

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirTypeScript))
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn ok(body: &str) -> Vec<String> {
    let source = english(&format!("main {{\n{body}\n}}\n"));
    run_source_clif_jit(&ClifRunRequest::new("tensor-bracket-range.fab", source))
        .assert_ok()
        .to_vec()
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
const V: &str = "let vector<f32, size 4> v ← [1.0, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>";

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn vector_bracket_range_slice_runs() {
    // WHY: a register vector slice keeps the vector family, so lowering builds
    // a fresh vector from the kept lanes instead of reading one lane.
    let body = format!(
        "{V}\n\
         let vector<f32, size 2> w ← v[1 ‥ 3]\n\
         print w[0]\n\
         print w[1]"
    );
    assert_eq!(ok(&body), ["2.0", "3.0"]);
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn vector_bracket_range_step_slice_runs() {
    let body = format!(
        "{V}\n\
         let vector<f32, size 2> w ← v[0 ‥ 4 step 2]\n\
         print w[0]\n\
         print w[1]"
    );
    assert_eq!(ok(&body), ["1.0", "3.0"]);
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn tensor_slice_legal_empty_full_and_stepped_windows_are_unchanged() {
    let body = "let tf32[2] grid ← [10.0, 20.0] ↦ tf32[2]\n\
                print grid.slice(2, 2).flatten()\n\
                print grid.slice(0, 2).flatten()\n\
                print grid.slice(0, 2, 2).flatten()\n\
                let signed start ← 1\n\
                let signed end ← 2\n\
                do { print grid.slice(start, end).flatten() } catch err { print err }";
    assert_eq!(ok(body), ["[]", "[10.0, 20.0]", "[10.0]", "[20.0]"]);
}

fn analyze_kernel(source: &str) -> AnalyzedModule {
    analyze_prepared_program_name(&session(), "kernel-range-slice.fab", &english(source))
        .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"))
}

#[test]
fn kernel_range_slice_access_is_composed_into_the_base_proven_index() {
    let source = r"
@ kernel
fn pick(tensor<f32, [1, 8]> src, mut tensor<f32, [1, 1]> dst) → void {
    for from dst at [i, j] thread lane let value {
        let _ row ← src[[i, 0 ‥ 8]]
        let _ stepped ← src[[i, 1 ‥ 8 step 2]]
        dst[[i, j]] ← row[[1]] + stepped[[1]] + value
    }
}
";
    let unit = analyze_kernel(source);
    let options = MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() };
    let lowered = lower_analyzed_unit(unit.application_view(), options)
        .unwrap_or_else(|errors| panic!("device lowering: {errors:?}"));
    let program = lowered.validated.program();
    let dump = dump_program(program);
    assert!(dump.contains(" * const signed 2"), "stepped axis must multiply by two:\n{dump}");
    assert!(dump.contains(" + const signed 1"), "slice start must be composed:\n{dump}");
    assert!(dump.contains("_0["), "the composed read must use the base tensor:\n{dump}");
    assert!(!dump.contains("tensor_slice_nd"), "{dump}");
    let debug = format!("{program:?}");
    assert!(debug.contains("ProvenIndex"), "a kernel slice access is proven on the base");
    assert!(
        !debug.contains("TensorSliceNd"),
        "a kernel slice emits no collection slice call"
    );
    assert!(!debug.contains("Collection("), "a kernel slice emits no collection call");
    let kernel = program
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "pick")
        })
        .expect("lowered kernel");
    assert!(
        kernel
            .locals
            .iter()
            .filter_map(|local| local.name)
            .all(|name| !matches!(lowered.interner.resolve(name), "row" | "stepped")),
        "slice bindings must not allocate MIR locals"
    );
}

#[test]
fn kernel_range_slice_write_lands_in_the_mutable_base() {
    let source = r"
@ kernel
fn scatter(tensor<f32, [1, 8]> src, mut tensor<f32, [1]> dst) → void {
    for from dst at [i] thread lane let value {
        mut tensor<f32, [8]> scratch ← [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] ↦ tensor<f32, [8]>
        scratch[[1 ‥ 8 step 2]][[i]] ← value + src[[i, 3]]
        dst[[i]] ← scratch[[1]]
    }
}
";
    let unit = analyze_kernel(source);
    let options = MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() };
    let lowered = lower_analyzed_unit(unit.application_view(), options)
        .unwrap_or_else(|errors| panic!("device lowering: {errors:?}"));
    let program = lowered.validated.program();
    let dump = dump_program(program);
    assert!(
        dump.contains(" * const signed 2"),
        "the stepped axis must multiply by two:\n{dump}"
    );
    assert!(
        dump.contains(" + const signed 1"),
        "the kept axis start must be composed:\n{dump}"
    );
    assert!(!dump.contains("tensor_slice_nd"), "{dump}");
    let debug = format!("{program:?}");
    assert!(
        debug.contains("ProvenIndex"),
        "a slice write composes a ProvenIndex on the base"
    );
    assert!(!debug.contains("TensorSliceNd"), "a slice write emits no collection slice call");
    assert!(dump.contains("_5["), "the slice write must land in the mutable base:\n{dump}");
}

#[test]
fn device_vector_slice_lowers_as_register_lane_aggregate() {
    let source = r"
@ kernel
fn take(vector<f32, size 4> values) → f32 {
    let vector<f32, size 2> picked ← values[0 ‥ 4 step 2]
    return picked[1]
}
";
    let unit = analyze_kernel(source);
    let options = MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() };
    let lowered = lower_analyzed_unit(unit.application_view(), options)
        .unwrap_or_else(|errors| panic!("device lowering: {errors:?}"));
    let debug = format!("{:?}", lowered.validated.program());
    assert!(!debug.contains("TensorSliceNd"), "vector slice stays a register aggregate");
    assert!(
        !debug.contains("Collection(Index)"),
        "vector slice uses lane projections, not collection calls"
    );
}

#[test]
fn vector_coordinate_fields_lower_through_pipeline() {
    let source = r"
fn maybe(vector<f32, size 4> ∪ none values) → vector<f32, size 3> ∪ none {
    return values?xyz
}
fn asserted(vector<f32, size 4> ∪ none values) → f32 {
    return values!x
}
@ kernel
fn take(vector<f32, size 4> values) → f32 {
    let vector<f32, size 3> picked ← values.xyz
    let vector<f32, size 2> repeated ← values.xx
    let vector<f32, size 4> reverse ← values.wzyx
    return picked.z + repeated.y + reverse.x + values.x
}
";
    let unit = analyze_kernel(source);
    let options = MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() };
    let lowered = lower_analyzed_unit(unit.application_view(), options)
        .unwrap_or_else(|errors| panic!("device lowering: {errors:?}"));
    let debug = format!("{:?}", lowered.validated.program());
    assert!(debug.contains("VectorLane(3)"), "{debug}");
    assert!(debug.contains("VectorLane(0)"), "{debug}");
    assert!(!debug.contains("Swizzle("), "{debug}");
}
