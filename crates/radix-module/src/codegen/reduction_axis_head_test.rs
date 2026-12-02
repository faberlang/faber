//! Shared pin for the axis-reduction loop head on Python and Swift, and for
//! the filter-guarded reduce head each backend refuses before emitting one.
//!
//! The refusal's flat code is `E1765` (`CodegenUnsupportedNotYet`), the
//! registered identity the uncatalogued `CODEGEN001` backend envelope refines
//! to when its `issue` names a `_not_yet` gap.

use crate::codegen::Target;
use crate::program::compile_cli_source;
use radix_diagnostics::{DiagnosticArg, DiagnosticId, DiagnosticPhase};

const AXIS_ONE_SOURCE: &str = r"main {
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tf32[2, 3] grid ← flat ↦ tensor<f32, [2, 3]>
    let tf32[2] rows ← grid.sum(axis 1)
    print rows[0]
    print rows[1]
}";

const AXIS_ZERO_SOURCE: &str = r"main {
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tf32[2, 3] grid ← flat ↦ tensor<f32, [2, 3]>
    let tf32[3] columns ← grid.sum(axis 0)
    print columns[0]
}";

const GUARDED_SOURCE: &str = r"fn filtered(tensor<i32, [3]> values) → i64 {
    return reduce via sum from values at [i] let value if value ≻ 0 {
        return value
    }
}
main {}";

fn emit(target: Target, name: &str, source: &str) -> String {
    let result = compile_cli_source(name, source, target);
    assert!(result.success(), "{target} compilation failed: {:?}", result.diagnostics);
    match (target, result.output) {
        (Target::HirPython, Some(crate::Output::Python(output))) => output.code,
        (Target::HirSwift, Some(crate::Output::Swift(output))) => output.code,
        _ => panic!("{target} compilation returned no source"),
    }
}

#[test]
fn axis_reduction_head_markers_are_shared_by_python_and_swift() {
    for (target, marker) in [
        (Target::HirPython, "group_axes=[0]"),
        (Target::HirSwift, ".sum(axis: 1)"),
    ] {
        let code = emit(target, "axis_one_head", AXIS_ONE_SOURCE);
        assert!(code.contains(marker), "{target} row head must carry {marker}: {code}");
    }
    for (target, marker) in [
        (Target::HirPython, "group_axes=[1]"),
        (Target::HirSwift, ".sum(axis: 0)"),
    ] {
        let code = emit(target, "axis_zero_head", AXIS_ZERO_SOURCE);
        assert!(code.contains(marker), "{target} column head must carry {marker}: {code}");
    }
}

#[test]
fn filter_guarded_reduce_head_is_refused_before_emission() {
    for target in [Target::HirPython, Target::HirSwift] {
        let result = compile_cli_source("guarded_reduce_head", GUARDED_SOURCE, target);
        assert!(!result.success(), "{target} filtered reduction must be refused");
        assert!(result.output.is_none(), "{target} refusal must not emit partial source");
        let errors: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.is_error())
            .collect();
        assert_eq!(errors.len(), 1, "{target}: {:?}", result.diagnostics);
        let error = errors[0];
        assert_eq!(error.phase, DiagnosticPhase::Codegen, "{target}");
        assert_eq!(error.diagnostic_id, Some(DiagnosticId::CodegenUnsupportedNotYet), "{target}");
        assert_eq!(error.code, Some("E1765"), "{target}");
        let expected = match target {
            Target::HirPython => vec![
                DiagnosticArg::new("issue", "python_target_unsupported_not_yet"),
                DiagnosticArg::new("construct", "reduction"),
            ],
            Target::HirSwift => vec![DiagnosticArg::new(
                "issue",
                "swift_reduction_source_unsupported_not_yet",
            )],
            _ => unreachable!(),
        };
        assert_eq!(error.args, expected, "{target}");
    }
}
