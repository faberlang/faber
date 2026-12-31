//! Provider-dependent source tests use the package driver to resolve Norma sinks.
use super::clif_harness_test::{
    ClifPackageOutput, ClifPackageRequest, build_config, run_package_clif_jit,
};
use super::{LoweredMirUnit, with_interpreted_lowered_package_mir};
use radix_mir::*;
use radix_module::lexer::Interner;
use radix_types::Primitive;

fn with_source<R>(source: &str, locale: &str, run: impl FnOnce(&ClifPackageRequest) -> R) -> R {
    let dir = crate::test_support::test_temp_dir("console-pipeline");
    let entry = dir.join("main.fab");
    std::fs::write(&entry, source).unwrap();
    let mut request = ClifPackageRequest::entry(entry).with_library_home(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native"),
    );
    match locale {
        "la" => request = request.with_latin_locale(),
        "en" => (),
        _ => panic!("unexpected locale {locale}"),
    }
    run(&request)
}

fn inspect_package<R>(
    source: &str,
    locale: &str,
    inspect: impl FnOnce(&LoweredMirUnit<'_>) -> R,
) -> R {
    with_source(source, locale, |request| {
        // Inspect the same linked library bodies as the package JIT. The external-target
        // probe leaves authored imports such as console.out to the backend provider.
        with_interpreted_lowered_package_mir(
            &build_config(request),
            &request.input,
            &crate::test_support::test_mir_seams(),
            inspect,
        )
        .unwrap_or_else(|errors| panic!("package lowering failed: {errors:?}"))
    })
}

fn execute(source: &str, locale: &str) -> ClifPackageOutput {
    with_source(source, locale, run_package_clif_jit)
}

fn run_case_clif_jit(source: &str, locale: &str) -> Vec<String> {
    let out = execute(source, locale);
    assert_eq!(out.stderr, "");
    out.assert_ok().to_vec()
}

/// Package linking canonicalizes direct statement calls to function IDs, while
/// failable terminators can still refer to the same body by source definition.
fn calls_function(callee: &MirCallee, target: &MirFunction) -> bool {
    match callee {
        MirCallee::Definition { source, .. } => target.source == Some(*source),
        MirCallee::Function(id) => target.id == *id,
        _ => false,
    }
}

/// Find a formatted literal consumed by the resolved failable sink, not just an
/// unrelated text constant or a call somewhere else in the function.
fn sink_block(
    program: &MirProgram,
    function: &MirFunction,
    interner: &Interner,
    literal: &str,
) -> usize {
    let sink = interner
        .lookup(radix_semantic::radix_contract::SINKING_METHOD)
        .expect("sink method");
    for (index, block) in function.blocks.iter().enumerate() {
        let MirTerminatorKind::TryCall { callee, args, .. } = &block.terminator.kind else {
            continue;
        };
        let [_, item] = args.as_slice() else { continue };
        let linked_sink = program
            .functions
            .iter()
            .any(|target| target.name == Some(sink) && calls_function(callee, target));
        if !linked_sink {
            continue;
        }
        for statement in &block.statements {
            let MirStatementKind::RuntimeCall {
                destination: Some(place),
                call,
            } = &statement.kind
            else {
                continue;
            };
            if !matches!(call.intrinsic, MirIntrinsic::FormatString { .. }) {
                continue;
            }
            let [MirOperand::Constant(MirConstant::String(text))] = call.args.as_slice() else {
                continue;
            };
            let consumed = match item {
                MirOperand::Temp(id) => {
                    place.base == MirPlaceBase::Temp(*id) && place.projections.is_empty()
                }
                MirOperand::Place(p) => p == place,
                _ => false,
            };
            if consumed && interner.resolve(*text).trim_matches('"') == literal {
                return index;
            }
        }
    }
    panic!("missing sink for {literal}: {function:#?}")
}

mod failable_copy_test;

use radix_types::{NumericWidth, Type};
fn trap_output(source: &str, locale: &str, expected: &str) -> String {
    let out = execute(source, locale);
    assert!(!out.prepare_failed && out.exit_code != Some(0), "{out:?}");
    assert!(out.stderr.contains(expected), "{out:?}");
    out.stdout_lines.into_iter().map(|s| s + "\n").collect()
}

mod range_head_nest_cases_test;

mod exponent_only_float_classification_test;

mod return_shape_test;

mod conversion_fault_metadata_test;

mod range_lockstep_preflight_test;

mod range_lockstep_jit_test;

mod range_lockstep_pipeline_test;

mod host_lane_test;

mod tensor_lockstep_pipeline_test;

mod record_policy_pipeline_test;

mod list_selection_pipeline_test;

mod wrapping_product_pipeline_test;

mod wide_shift_pipeline_test;

mod routed_contraction_pipeline_test;

mod wide_list_store_pipeline_test;

mod heap_pipeline_test;

mod optional_tensor_shape_pipeline_test;

mod optional_policy_call_pipeline_test;

mod optional_mut_pipeline_test;

mod unsupported_probe_test;

mod control_test;

mod reduction_test;

mod shaped_conversion_test;
mod space_map_pipeline_test;
