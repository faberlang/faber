#![cfg(feature = "private-tests")]
//! Per-target width, range, call-graph, and callback requirements.

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::passes::kernel_requirements::{
    KernelExtentCondition, KernelNumericPolicy, KernelRangeExpr, KernelRequirementFailure,
    KernelTargetRequirement, KernelTrappingStore, KernelValueRange, KernelWidthRequirement,
    merge_seeded_target_report,
};
use crate::test_support::{analyze_source_la, analyze_source_with_config};
use crate::{NumericWidth, Primitive};
use radix_diagnostics::DiagnosticId;
use radix_hir::DefId;
use radix_lexer::Span;
use radix_target::Target;

fn analyze_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn target_row<'a>(
    fixture: &'a crate::test_support::AnalyzedFixture,
    name: &str,
    target: Target,
) -> &'a crate::passes::kernel_requirements::KernelTargetRequirement {
    let kernel = fixture
        .kernel_requirements
        .kernels
        .iter()
        .find(|kernel| kernel.name == name)
        .unwrap_or_else(|| panic!("missing kernel requirement row for {name}"));
    kernel
        .target_reports
        .iter()
        .find(|row| row.target == target)
        .unwrap_or_else(|| panic!("missing {target:?} row for {name}"))
}

fn params_interface(
    whole: Option<crate::file_interface::InterfaceConstValue>,
    frac: Option<crate::file_interface::InterfaceConstValue>,
) -> crate::file_interface::FileInterface {
    use crate::file_interface::{FileExport, FileExportKind, InterfaceTypeSnapshot};
    let mut interface = crate::file_interface::FileInterface::new();
    interface.insert(FileExport {
        name: "CLK_T_WHOLE".to_owned(),
        kind: FileExportKind::Const(
            InterfaceTypeSnapshot::Primitive(crate::Primitive::Int),
            whole,
        ),
    });
    interface.insert(FileExport {
        name: "CLK_T_FRAC".to_owned(),
        kind: FileExportKind::Const(
            InterfaceTypeSnapshot::Primitive(crate::Primitive::Int),
            frac,
        ),
    });
    interface
}

fn analyze_en_with_params(
    source: &str,
    whole: Option<crate::file_interface::InterfaceConstValue>,
    frac: Option<crate::file_interface::InterfaceConstValue>,
) -> crate::test_support::AnalyzedFixture {
    use crate::passes::visibility_annotation::VisibilityTier::Public;
    use std::collections::BTreeMap;
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    config.namespace_exports = BTreeMap::from([(
        "params".to_owned(),
        BTreeMap::from([
            ("CLK_T_WHOLE".to_owned(), Public),
            ("CLK_T_FRAC".to_owned(), Public),
        ]),
    )]);
    config.file_interfaces = BTreeMap::from([("params".to_owned(), params_interface(whole, frac))]);
    analyze_source_with_config(source, config)
}

#[test]
fn imported_const_without_folded_value_keeps_out_of_range() {
    let fixture = analyze_en_with_params(
        r#"
import from "./params" params

@ kernel
@ public
fn now(tensor<f32, [24]> clock) → f32 {
    return clock[params.CLK_T_WHOLE] + clock[params.CLK_T_FRAC]
}
"#,
        None,
        None,
    );
    let now = target_row(&fixture, "now", Target::MirAmd);
    assert!(
        now.failures.iter().any(|failure| matches!(
            failure,
            KernelRequirementFailure::IntermediateOutOfRange { .. }
        )),
        "{:?}",
        now.failures
    );
}

#[test]
fn imported_const_index_folds_to_its_exact_value() {
    let fixture = analyze_en_with_params(
        r#"
import from "./params" params

@ kernel
@ public
fn now(tensor<f32, [24]> clock) → f32 {
    return clock[params.CLK_T_WHOLE] + clock[params.CLK_T_FRAC]
}
"#,
        Some(crate::file_interface::InterfaceConstValue::Int(0)),
        Some(crate::file_interface::InterfaceConstValue::Int(1)),
    );
    let now = target_row(&fixture, "now", Target::MirAmd);
    assert!(
        !now.failures.iter().any(|failure| matches!(
            failure,
            KernelRequirementFailure::IntermediateOutOfRange { .. }
        )),
        "{:?}",
        now.failures
    );
}

#[test]
fn module_const_index_folds_to_its_exact_value() {
    let fixture = analyze_en(
        r"
const i32 K = 4

@ kernel
@ public
fn pick(tensor<f32, [8]> x) → f32 {
    return x[[K]]
}

@ kernel
@ public
fn bad(tensor<f32, [8]> x, signed j) → f32 {
    return x[[j + 0]]
}
",
    );

    let pick = target_row(&fixture, "pick", Target::MirAmd);
    assert!(pick.admitted, "{:?}", pick.failures);
    assert_eq!(
        pick.failures,
        [] as [crate::passes::kernel_requirements::KernelRequirementFailure; 0]
    );

    // A 64-bit index is a kernel value now, but the address it forms is not
    // proven to fit the device index path.
    let bad = target_row(&fixture, "bad", Target::MirAmd);
    assert!(
        bad.failures.iter().any(|failure| matches!(
            failure,
            KernelRequirementFailure::UnsupportedIntegerRange { .. }
        )),
        "{:?}",
        bad.failures
    );
}

#[test]
fn wrapping_i32_is_admitted_only_on_implemented_device_leaves() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn wrapping_sum(wrapping<i32> left, wrapping<i32> right) → wrapping<i32> {
    return left + right
}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);

    for target in [Target::MirMetal] {
        let report = target_row(&fixture, "wrapping_sum", target);
        assert!(report.admitted, "{target:?}: {:?}", report.failures);
        assert_eq!(
            report.trapping_stores,
            [] as [crate::passes::kernel_requirements::KernelTrappingStore; 0]
        );
        assert!(report.widths.iter().any(|width| {
            width.policy == crate::passes::kernel_requirements::KernelNumericPolicy::Wrapping
                && width.width == crate::NumericWidth::I32
        }));
    }

    let amd = target_row(&fixture, "wrapping_sum", Target::MirAmd);
    // MirAmd lacks a wrapping integer kernel path: that capability fact stays
    // in the target row, so `fixture.is_ok()` above still holds.
    assert!(!amd.admitted);
    assert!(amd.failures.iter().any(|failure| matches!(
        failure,
        KernelRequirementFailure::UnsupportedIntegerWidth {
            width: crate::NumericWidth::I32,
            ..
        }
    )));
}

#[test]
fn sub32_integer_widths_and_bf16_are_admitted() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn add8(u8 a, u8 b) → u8 {
    return (a + b) / 2
}

@ kernel
@ public
fn mix(i16 a, u16 b) → i32 {
    return a ↦ i32
}

@ kernel
@ public
fn bf(tensor<bf16, [4]> x) → bf16 {
    return x[[0]]
}

@ kernel
@ public
fn wrap8(wrapping<u8> a, wrapping<u8> b) → wrapping<u8> {
    return a + b
}

main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);

    let exact_widths = [
        ("add8", crate::NumericWidth::U8),
        ("mix", crate::NumericWidth::I16),
        ("mix", crate::NumericWidth::U16),
        ("bf", crate::NumericWidth::BF16),
    ];
    for (name, width) in exact_widths {
        for target in [Target::MirMetal] {
            let report = target_row(&fixture, name, target);
            assert!(
                report.admitted,
                "{target:?} refused {name}: {:?}",
                report.failures
            );
            assert!(
                report.widths.iter().any(|row| row.width == width),
                "{target:?} {name} missing a widths row for {width:?}"
            );
        }
    }

    let metal = target_row(&fixture, "wrap8", Target::MirMetal);
    assert!(
        metal.admitted,
        "MirMetal refused wrap8: {:?}",
        metal.failures
    );
    assert!(metal.widths.iter().any(|row| {
        row.policy == crate::passes::kernel_requirements::KernelNumericPolicy::Wrapping
            && row.width == crate::NumericWidth::U8
    }));

    let amd = target_row(&fixture, "wrap8", Target::MirAmd);
    assert!(!amd.admitted);
    assert!(amd.failures.iter().any(|failure| matches!(
        failure,
        KernelRequirementFailure::UnsupportedIntegerWidth {
            width: crate::NumericWidth::U8,
            ..
        }
    )));
}

#[test]
fn wrapping_word_intermediates_observed_before_store_live_in_the_64_bit_range() {
    // Ruling 2026-10-28: a wrapping word reduces once, at the store; the exact
    // value an observer reads lives in the host's 64-bit intermediate range.
    // Beyond the portable 32-bit envelope it needs a 64-bit lane: Metal
    // computes it in its carrier (`radix_mir::wide_carriers`), and the targets
    // without one refuse it by name. It is never a check error.
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn signed_sub(wrapping<i32> left, wrapping<i32> right) → bool {
    return left - right ≺ left
}

@ kernel
@ public
fn signed_mul(wrapping<i32> left, wrapping<i32> right) → bool {
    return left * right ≻ left
}

@ kernel
@ public
fn signed_neg(wrapping<i32> value, wrapping<i32> bound) → bool {
    return -value ≻ bound
}

@ kernel
@ public
fn unsigned_sub(wrapping<u32> left, wrapping<u32> right) → bool {
    return left - right ≺ left
}

@ kernel
@ public
fn nested_add_div(wrapping<i32> left, wrapping<i32> right) → bool {
    return (left + right) / 2 ≻ left
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);

    for name in [
        "signed_sub",
        "signed_mul",
        "signed_neg",
        "unsigned_sub",
        "nested_add_div",
    ] {
        for target in Target::DEVICE_TARGETS {
            let report = target_row(&fixture, name, target);
            if target.supports_wide_kernel_values() {
                assert!(
                    report.admitted,
                    "{target:?} carries {name} in 64 bits: {:?}",
                    report.failures
                );
                continue;
            }
            assert!(
                !report.admitted,
                "{target:?} admitted {name}: {:?}",
                report.failures
            );
            assert!(
                report.failures.iter().any(|failure| matches!(
                    failure,
                    KernelRequirementFailure::UnsupportedIntegerWidth {
                        width: NumericWidth::I64,
                        ..
                    }
                )),
                "{target:?} must refuse {name} by naming the 64-bit lane: {:?}",
                report.failures
            );
        }
    }
}

#[test]
fn wrapping_u64_intermediates_beyond_64_bits_are_check_errors() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn sub(wrapping<u64> left, wrapping<u64> right) → bool {
    return left - right ≺ left
}

@ kernel
@ public
fn neg(wrapping<u64> value, wrapping<u64> bound) → bool {
    return -value ≻ bound
}

@ kernel
@ public
fn add_div(wrapping<u64> left, wrapping<u64> right) → bool {
    return (left + right) / 2 ≻ left
}
main {}
",
    );
    let extents: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter(|error| {
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::KernelWideIntermediate)
        })
        .filter_map(|error| error.args.iter().find(|arg| arg.name == "extent"))
        .map(|arg| arg.value.as_str())
        .collect();
    assert_eq!(
        extents.len(),
        3,
        "one check error per kernel: {:?}",
        fixture.diagnostics
    );
    for name in ["sub", "neg", "add_div"] {
        for target in Target::DEVICE_TARGETS {
            let report = target_row(&fixture, name, target);
            assert!(
                report.failures.iter().any(|failure| matches!(
                    failure,
                    KernelRequirementFailure::IntermediateOutOfRange { .. }
                )),
                "{target:?} {name}: {:?}",
                report.failures
            );
        }
    }
}

#[test]
fn symbolic_indexed_coordinate_is_retained_as_a_store_condition() {
    let fixture = analyze_source_la(
        r"
@ nucleum
@ publica
functio copy_coordinate<magnitudo N>(
    tensor<f32, [N]> input,
    varia tensor<u32, [N]> output
) → vacuum {
    itera ex input apud [i] sit value {
        output[i] ← i
    }
}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);

    let report = target_row(&fixture, "copy_coordinate", Target::MirMetal);
    // Operator ruling: a launch-time extent condition counts as proof, so the
    // symbolic coordinate stays admitted and the condition is recorded.
    assert!(report.admitted, "{:?}", report.failures);
    assert!(
        report.extent_conditions.iter().any(|condition| {
            condition.minimum == 0 && condition.maximum == i128::from(u32::MAX)
        })
    );
}

#[test]
fn transitive_wide_width_refusal_closes_the_calling_kernel_on_narrow_targets() {
    let fixture = analyze_source_la(
        r"
@ nucleum
functio wide_helper(i64 value) → vacuum {
    tacet
}

@ nucleum
@ publica
functio caller(f32 value) → f32 {
    wide_helper(1)
    redde value
}
",
    );
    assert!(
        !fixture.diagnostics.iter().any(|error| error.is_error()),
        "a 64-bit helper is a capability fact, not a check error: {:?}",
        fixture.diagnostics
    );

    for name in ["wide_helper", "caller"] {
        let metal = target_row(&fixture, name, Target::MirMetal);
        assert!(metal.admitted, "{name}: {:?}", metal.failures);
    }
    for target in [Target::MirAmd] {
        let helper = target_row(&fixture, "wide_helper", target);
        assert!(!helper.admitted);
        assert!(helper.failures.iter().any(|failure| matches!(
            failure,
            KernelRequirementFailure::UnsupportedIntegerWidth {
                width: NumericWidth::I64,
                ..
            }
        )));
        let caller = target_row(&fixture, "caller", target);
        assert!(!caller.admitted);
        assert!(
            caller.failures.iter().any(|failure| matches!(
                failure,
                KernelRequirementFailure::CalleeNotAdmitted { .. }
            ))
        );
    }
}

#[test]
fn tensor_division_requires_a_proof_that_each_divisor_lane_is_nonzero() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn tensor_division(
    tensor<wrapping<i32>, [4]> dividend,
    tensor<wrapping<i32>, [4]> divisor
) → void {
    let tensor<wrapping<i32>, [4]> quotient ← dividend.divided(divisor)
}
",
    );
    assert!(
        fixture.diagnostics.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::KernelExtentUnproven)),
        "the unproven divisor extent is a check error: {:?}",
        fixture.diagnostics
    );
    assert_eq!(
        diagnostic_arg(&fixture, DiagnosticId::KernelExtentUnproven, "extent"),
        Some("unknown"),
        "{:?}",
        fixture.diagnostics
    );

    let report = target_row(&fixture, "tensor_division", Target::MirMetal);
    assert!(!report.admitted);
    assert!(report.failures.iter().any(|failure| matches!(
        failure,
        KernelRequirementFailure::DivideByZeroPossible { .. }
    )));
}

#[test]
fn recursion_is_a_per_target_requirement_failure() {
    let fixture = analyze_source_la(
        r"
@ nucleum
@ publica
functio recursive(f32 value) → f32 {
    redde recursive(value)
}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);

    let report = target_row(&fixture, "recursive", Target::MirMetal);
    assert!(report.recursive);
    assert!(!report.admitted);
    assert!(
        report
            .failures
            .contains(&KernelRequirementFailure::RecursiveCall)
    );
}

#[test]
fn mutually_recursive_kernels_stay_a_per_target_failure_not_a_check_error() {
    // A recursive kernel pair is a capability fact, not a language error: the
    // call cycle is reported per target row, and the check itself stays ok.
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn ping(f32 value) → f32 {
    return pong(value)
}

@ kernel
@ public
fn pong(f32 value) → f32 {
    return ping(value)
}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);

    for name in ["ping", "pong"] {
        let report = target_row(&fixture, name, Target::MirMetal);
        assert!(report.recursive, "{name} sits on the call cycle");
        assert!(!report.admitted, "{name} is refused on Metal");
        assert!(
            report
                .failures
                .contains(&KernelRequirementFailure::RecursiveCall),
            "{name}: {:?}",
            report.failures
        );
    }
}

#[test]
fn limes_callback_gets_shift_and_symbolic_extent_range_facts() {
    let fixture = analyze_en(
        r"
interface EdgePolicy<C> { fn remap(C coord) → C }
class ZeroGhost implements EdgePolicy<vector<i32, size 1>> {
    fn remap(vector<i32, size 1> coord) → vector<i32, size 1> {
        return coord
    }
}

@ kernel
@ public
fn map_edges<size N>(
    tensor<f32, [N]> input,
    mut tensor<f32, [N]> output
) → void {
    let tensor<f32, [N]> mapped ← input.shift([1]).edge<via ZeroGhost>()
    for from mapped at [i] let value {
        output[i] ← value
    }
}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);

    let report = target_row(&fixture, "map_edges", Target::MirMetal);
    assert!(report.admitted, "{:?}", report.failures);
    assert!(
        report
            .extent_conditions
            .iter()
            .any(|condition| condition.minimum == i128::from(i32::MIN)
                && condition.maximum == i128::from(i32::MAX)),
        "limes must retain the i32 callback narrowing condition: {:?}",
        report.extent_conditions
    );
}

#[test]
fn untyped_float_constants_adopt_the_float_width_they_meet() {
    // K15b: `0.0` has no width of its own, so an f32 kernel that compares or
    // scales by constants must not demand f64.
    let fixture = analyze_source_la(
        r"
@ nucleum
@ publica
functio relu(f32 value) → f32 {
    si value ≻ 0.0 {
        redde value * 2.0 - 1.5
    }
    redde -0.5
}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);

    for target in [Target::MirMetal] {
        let report = target_row(&fixture, "relu", target);
        assert!(report.admitted, "{target:?}: {:?}", report.failures);
    }
}

#[test]
fn f64_conversion_and_integer_true_division_are_legal_but_target_specific() {
    // Only an untyped constant is width-free. A conversion to a sized float
    // carries that float's width; the target decides whether it can carry f64.
    let fixture = analyze_source_la(
        r"
@ nucleum
@ publica
functio widen(f32 value) → f64 {
    redde value ↦ f64
}

@ nucleum
@ publica
functio divide(i32 numerator, i32 denominator) → f64 {
    redde numerator ÷ denominator
}
",
    );
    assert!(
        fixture.is_ok(),
        "f64 conversion and true division are legal in kernels: {:?}",
        fixture.diagnostics
    );
    for name in ["widen", "divide"] {
        for target in Target::DEVICE_TARGETS {
            let report = target_row(&fixture, name, target);
            assert!(
                !report.admitted,
                "{name} on {target:?}: {:?}",
                report.failures
            );
            assert!(
                report.failures.iter().any(|failure| matches!(
                    failure,
                    KernelRequirementFailure::UnsupportedFloatWidth {
                        width: NumericWidth::F64,
                        ..
                    }
                )),
                "{name} on {target:?}: {:?}",
                report.failures
            );
        }
    }
}

#[test]
fn kernel_with_static_extents_records_no_entry_shape_relation() {
    // K15a: a statically sized kernel parameter is checked at the typed call
    // site; the kernel itself carries no entry relation.
    let fixture = analyze_source_la(
        r"
@ nucleum
@ publica
functio scale(tensor<f32, [5]> input, varia tensor<f32, [5]> output) → vacuum {
    itera ex input apud [i] sit value {
        output[i] ← value * 2.0
    }
}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    assert!(
        fixture.result.shape_obligations.functions.is_empty(),
        "{:?}",
        fixture.result.shape_obligations.functions
    );
    let report = target_row(&fixture, "scale", Target::MirMetal);
    assert!(report.admitted, "{:?}", report.failures);
}

#[test]
fn host_function_with_a_repeated_size_symbol_keeps_its_entry_relation() {
    let fixture = analyze_source_la(
        r"
functio same<magnitudo N>(tensor<f32, [N]> left, tensor<f32, [N]> right) → f32 {
    redde left.mean() + right.mean()
}

incipit {
    sit tensor<f32, [3]> a ← vacua
    nota same(a, a)
}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    assert_eq!(fixture.result.shape_obligations.functions.len(), 1);
}

#[test]
fn vector_literal_over_untyped_float_constants_requires_no_f64() {
    // K15b: `[x, 2.0, 3.0, 4.0] ↦ vf32[4]` is f32 end to end; the list
    // literal's untyped constants must not demand f64.
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn productum(f32 x) → f32 {
    let vf32[4] a ← [x, 2.0, 3.0, 4.0] ↦ vf32[4]
    let vf32[4] b ← [1.0, 1.0, 1.0, 1.0] ↦ vf32[4]
    return a.dot(b)
}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);

    for target in [Target::MirMetal] {
        let report = target_row(&fixture, "productum", target);
        assert!(report.admitted, "{target:?}: {:?}", report.failures);
    }
}

#[test]
fn explicit_f64_array_literal_is_legal_but_refused_by_portable_targets() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn wide(f64 x) → f64 {
    let vf64[2] a ← [x, 2.0] ↦ vf64[2]
    return a.dot(a)
}
",
    );
    assert!(
        fixture.is_ok(),
        "f64 is legal in kernels: {:?}",
        fixture.diagnostics
    );
    for target in Target::DEVICE_TARGETS {
        let report = target_row(&fixture, "wide", target);
        assert!(!report.admitted, "{target:?} has no native f64 lane");
        assert!(
            report.failures.iter().any(|failure| matches!(
                failure,
                KernelRequirementFailure::UnsupportedFloatWidth {
                    width: NumericWidth::F64,
                    ..
                }
            )),
            "{target:?}: {:?}",
            report.failures
        );
    }
}

#[test]
fn lane_loop_copy_is_admitted_under_the_extent_product_condition() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn copy(tensor<f32, [_, _]> src, mut tensor<f32, [_, _]> dst) → void {
    for from src at [i, j] thread lane let v {
        dst[[i, j]] ← v
    }
}
main {}
",
    );
    let report = target_row(&fixture, "copy", Target::MirMetal);
    assert!(report.admitted, "{:?}", report.failures);
    assert!(
        report.extent_conditions.iter().any(|condition| {
            condition.minimum == i128::from(i32::MIN) && condition.maximum == i128::from(u32::MAX)
        }),
        "the linear lane address is bounded by a recorded extent condition: {:?}",
        report.extent_conditions
    );
}

#[test]
fn arbitrary_scalar_coordinates_into_a_tensor_stay_rejected() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn pick(tf32[_, _] input, mut tf32[_, _] output, u32 y, u32 x) → void {
    output[[y, x]] ← input[[y, x]]
}
main {}
",
    );
    assert_eq!(
        diagnostic_arg(&fixture, DiagnosticId::KernelExtentUnproven, "extent"),
        Some("unknown"),
        "arbitrary coordinates are an unproven extent: {:?}",
        fixture.diagnostics
    );

    let report = target_row(&fixture, "pick", Target::MirMetal);
    assert!(!report.admitted);
    assert!(
        report.failures.iter().any(|failure| matches!(
            failure,
            KernelRequirementFailure::UnsupportedIntegerRange { .. }
        )),
        "{:?}",
        report.failures
    );
}

fn reduction_store_report(
    source: &str,
    name: &str,
) -> (
    crate::test_support::AnalyzedFixture,
    crate::passes::kernel_requirements::KernelTargetRequirement,
) {
    let fixture = analyze_en(source);
    let report = target_row(&fixture, name, Target::MirMetal).clone();
    (fixture, report)
}

#[test]
fn rank_one_argmax_over_a_literal_extent_stores_into_i32() {
    let (fixture, report) = reduction_store_report(
        r"
@ kernel
@ public
fn peak(tensor<f32, [32]> src, mut tensor<i32, [1]> out) → void {
    out[0] ← reduce via argmax from src at [i] thread lane let v { return v }
}
main {}
",
        "peak",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    assert!(report.admitted, "{:?}", report.failures);
    assert_eq!(
        report.trapping_stores,
        [] as [crate::passes::kernel_requirements::KernelTrappingStore; 0]
    );
}

#[test]
fn rank_one_argmin_over_a_symbolic_extent_keeps_its_nullable_result() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn trough(tensor<f32, [_]> src, mut tensor<i32, [1]> out) → void {
    out[0] ← reduce via argmin from src at [i] thread lane let v { return v }
}
main {}
",
    );
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ReductionNullableResultRequiresCoalesce)),
        "a symbolic extent may be empty, so the argmin result remains optional: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn count_over_a_literal_extent_stores_into_i32() {
    let (fixture, report) = reduction_store_report(
        r"
@ kernel
@ public
fn tally(tensor<f32, [4, 32]> src, mut tensor<i32, [1]> out) → void {
    out[0] ← reduce via count from src at [i, j] thread lane let v { return v ≻ 1.0 }
}
main {}
",
        "tally",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    assert!(report.admitted, "{:?}", report.failures);
}

#[test]
fn an_integer_max_reduction_into_i32_is_a_checked_store() {
    let (fixture, report) = reduction_store_report(
        r"
@ kernel
@ public
fn widest(tensor<signed, [32]> src, mut tensor<i32, [1]> out) → void {
    out[0] ← reduce via max from src at [i] thread lane let v { return v }
}
main {}
",
        "widest",
    );
    // The maximum of `int` values may or may not fit `i32`: the store is
    // checked at run time (ruling 18, option F), not refused.
    assert_eq!(
        diagnostic_arg(&fixture, DiagnosticId::KernelTrappingStore, "width"),
        None,
        "{:?}",
        fixture.diagnostics
    );
    assert!(
        !report
            .failures
            .iter()
            .any(|failure| matches!(failure, KernelRequirementFailure::StoreOutOfRange { .. })),
        "{:?}",
        report.failures
    );
    assert_eq!(
        report
            .trapping_stores
            .iter()
            .map(|store| store.width)
            .collect::<Vec<_>>(),
        [NumericWidth::I32]
    );
}

#[test]
fn two_kernel_argmax_indices_feed_a_checked_gather() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn row_argmax<size P, size M>(tensor<f32, [P]> rows, tensor<f32, [P, M]> src, mut tensor<i32, [P]> indices) → void {
    for from rows at [p] thread lane let e {
        mut f32 best ← src[[p, 0]]
        mut i32 bi ← 0
        for range 1 ‥ M let k {
            if src[[p, k]] ≻ best {
                best ← src[[p, k]]
                bi ← k
            }
        }
        indices[[p]] ← bi
    }
}

@ kernel
@ public
fn gather<size P, size M>(tensor<f32, [P]> rows, tensor<f32, [P, M]> src, tensor<i32, [P]> indices, mut tensor<f32, [P]> out) → void {
    for from rows at [p] thread lane let e {
        let i32 k ← indices[[p]]
        if k ≽ 0 and k ≺ M {
            out[[p]] ← src[[p, k]]
        }
    }
}

main {
    let tensor<f32, [2]> rows ← tf32[2] {}
    mut tensor<f32, [2, 4]> src ← tf32[2, 4] {}
    mut tensor<i32, [2]> indices ← ti32[2] {}
    mut tensor<f32, [2]> out ← tf32[2] {}
    src[[0, 0]] ← 1.0
    src[[0, 1]] ← 9.0
    src[[0, 2]] ← 5.0
    src[[0, 3]] ← 2.0
    src[[1, 0]] ← 7.0
    src[[1, 1]] ← 3.0
    src[[1, 2]] ← 12.0
    src[[1, 3]] ← 8.0
    row_argmax(rows, src, mut indices)
    gather(rows, src, indices, mut out)
}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    for name in ["row_argmax", "gather"] {
        for target in [Target::MirMetal] {
            let report = target_row(&fixture, name, target);
            assert!(
                report.admitted,
                "{name} on {target:?}: {:?}",
                report.failures
            );
        }
    }
}

#[test]
fn checked_mutable_i32_local_reads_remain_in_range_after_a_loop() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn idx<size P, size M>(tensor<f32, [P, M]> dom, mut tensor<i32, [P, M]> out, i32 n) → void {
    for from dom at [p, m] thread lane let e {
        mut i32 bi ← -1
        for exclusive n let k {
            bi ← k
        }
        out[[p, m]] ← bi
    }
}
main {}
",
    );
    assert!(
        fixture.is_ok(),
        "diagnostics: {:?}; requirements: {:?}",
        fixture.diagnostics,
        fixture.kernel_requirements.kernels
    );
    for target in [Target::MirMetal] {
        let report = target_row(&fixture, "idx", target);
        assert!(report.admitted, "{target:?}: {:?}", report.failures);
        assert!(
            report.trapping_stores.is_empty(),
            "{:?}",
            report.trapping_stores
        );
    }
}

#[test]
fn local_store_proofs_keep_wider_values_checked() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn over(i32 source, mut tensor<i32, [1]> out) → void {
    mut i32 bi ← source
    out[0] ← bi + 1
}

@ kernel
@ public
fn wide(signed source, mut tensor<i32, [1]> out) → void {
    mut signed bi ← source
    out[0] ← bi
}

@ kernel
@ public
fn bad(i32 source, mut tensor<i32, [1]> out) → void {
    mut i32 bi ← source
    bi ← bi + 1
    out[0] ← bi
}
main {}
",
    );
    // A local's proof never admits a value wider than the slot: each final
    // `i32` store stays checked at run time (ruling 18, option F).
    for name in ["over", "wide", "bad"] {
        let report = target_row(&fixture, name, Target::MirMetal);
        assert!(
            report
                .trapping_stores
                .iter()
                .any(|store| store.width == NumericWidth::I32),
            "{name} must keep its i32 store checked: {:?}",
            report
        );
    }
}

/// Whether the fixture contains a diagnostic with this catalog identity.
fn has_diagnostic_identity(
    fixture: &crate::test_support::AnalyzedFixture,
    code: &str,
    id: DiagnosticId,
) -> bool {
    fixture.diagnostics.iter().any(|diagnostic| {
        crate::semantic_spec(diagnostic.kind).code == code && diagnostic.diagnostic_id == Some(id)
    })
}

/// Named argument of the first diagnostic carrying `id`.
fn diagnostic_arg<'a>(
    fixture: &'a crate::test_support::AnalyzedFixture,
    id: DiagnosticId,
    name: &str,
) -> Option<&'a str> {
    fixture
        .diagnostics
        .iter()
        .find(|error| error.diagnostic_id == Some(id))
        .and_then(|error| error.args.iter().find(|arg| arg.name == name))
        .map(|arg| arg.value.as_str())
}

/// Assert that `name` checks clean and carries `width` as a per-target fact:
/// admitted on Metal, refused by name (never a check error) on WGSL and AMD.
fn assert_wide_width_is_a_capability_fact(
    fixture: &crate::test_support::AnalyzedFixture,
    name: &str,
    width: NumericWidth,
) {
    assert!(fixture.is_ok(), "{name}: {:?}", fixture.diagnostics);
    let metal = target_row(fixture, name, Target::MirMetal);
    assert!(metal.admitted, "{name}: {:?}", metal.failures);
    assert!(
        metal.widths.iter().any(|row| row.width == width),
        "{name}: missing a {width:?} widths row"
    );
    for target in [Target::MirAmd] {
        let row = target_row(fixture, name, target);
        assert!(!row.admitted, "{target:?} admitted {name}");
        assert!(
            row.failures.iter().any(|failure| matches!(
                failure,
                KernelRequirementFailure::UnsupportedIntegerWidth { width: refused, .. }
                    if *refused == width
            )),
            "{target:?} {name} must refuse {width:?} by name: {:?}",
            row.failures
        );
    }
}

#[test]
fn wide_integer_kernel_values_pass_check_and_report_per_target() {
    // Ruling 2026-10-28: i64, u64 and wrapping<u64> are kernel values.
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn k_i64(i64 x) → i64 {
    return x
}

@ kernel
@ public
fn k_u64(u64 x) → u64 {
    return x
}

@ kernel
@ public
fn k_wrap(wrapping<u64> a, wrapping<u64> b) → wrapping<u64> {
    return a + b
}

@ kernel
@ public
fn k_tensor(tensor<u64, [4]> src, mut tensor<u64, [4]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v
    }
}
main {}
",
    );
    assert_wide_width_is_a_capability_fact(&fixture, "k_i64", NumericWidth::I64);
    assert_wide_width_is_a_capability_fact(&fixture, "k_u64", NumericWidth::U64);
    assert_wide_width_is_a_capability_fact(&fixture, "k_wrap", NumericWidth::U64);
    assert_wide_width_is_a_capability_fact(&fixture, "k_tensor", NumericWidth::U64);
}

#[test]
fn saturating_u64_passes_check_and_keeps_its_lowering_deferral() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn k(saturating<u64> x) → saturating<u64> {
    return x
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let metal = target_row(&fixture, "k", Target::MirMetal);
    assert!(
        metal.failures.iter().all(|failure| matches!(
            failure,
            KernelRequirementFailure::SaturatingLoweringDeferred { .. }
        )),
        "the only Metal blocker is the saturating deferral every width has: {:?}",
        metal.failures
    );
    let wgsl = target_row(&fixture, "k", Target::MirAmd);
    assert!(wgsl.failures.iter().any(|failure| matches!(
        failure,
        KernelRequirementFailure::UnsupportedIntegerWidth {
            width: NumericWidth::U64,
            ..
        }
    )));
}

#[test]
fn d64_kernel_values_pass_check_and_report_per_target() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn k_id(d64 x) → d64 {
    return x
}

@ kernel
@ public
fn k_sum(tensor<d64, [4]> a, tensor<d64, [4]> b, mut tensor<d64, [4]> out) → void {
    for from a at [i] thread lane let x {
        out[[i]] ← x + b[[i]]
    }
}

@ kernel
@ public
fn k_mul(d64 a, d64 b) → d64 {
    return a * b
}
main {}
",
    );
    assert_wide_width_is_a_capability_fact(&fixture, "k_id", NumericWidth::D64);
    assert_wide_width_is_a_capability_fact(&fixture, "k_sum", NumericWidth::D64);
    assert_wide_width_is_a_capability_fact(&fixture, "k_mul", NumericWidth::D64);
}

#[test]
fn d64_kernel_carrier_bounds_defer_possible_overflow_to_runtime() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn decision_step(d64 dx, d64 dy, d64 dz) → d64 {
    return dx * dx + dy * dy + dz * dz
}

@ kernel
@ public
fn product(d64 a, d64 b) → d64 {
    return a * b
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    for name in ["decision_step", "product"] {
        let metal = target_row(&fixture, name, Target::MirMetal);
        assert!(metal.admitted, "{name}: {:?}", metal.failures);
    }
}

#[test]
fn integer_intermediate_beyond_64_bits_is_a_check_error() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn sum(u64 a, u64 b) → u64 {
    return a + b
}
main {}
",
    );
    assert_eq!(
        diagnostic_arg(&fixture, DiagnosticId::KernelWideIntermediate, "extent"),
        Some("0..36893488147419103230"),
        "{:?}",
        fixture.diagnostics
    );
}

#[test]
fn f64_kernel_values_are_legal_but_refused_by_the_portable_device_rows() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn k(f64 x) → f64 {
    return x * 2.0
}
main {}
",
    );
    assert!(
        fixture.is_ok(),
        "f64 is legal in kernels: {:?}",
        fixture.diagnostics
    );
    for target in Target::DEVICE_TARGETS {
        let report = target_row(&fixture, "k", target);
        assert!(!report.admitted, "{target:?}: {:?}", report.failures);
        assert!(
            report.failures.iter().any(|failure| matches!(
                failure,
                KernelRequirementFailure::UnsupportedFloatWidth {
                    width: NumericWidth::F64,
                    ..
                }
            )),
            "{target:?}: {:?}",
            report.failures
        );
    }
}

#[test]
fn the_f64_row_that_refuses_portable_targets_is_the_cpu_admitted_row() {
    // Device-limits ruling 1 (2026-10-31): one backend does not limit the
    // language. The CPU device and CUDA admit f64 natively, so the report
    // records the requirement itself while exactly the three portable rows
    // refuse it. There is no CPU or CUDA row to refuse: admission there is
    // the device image's own native-lane decision (proven end to end by the
    // faber CPU-device f64 regression), never a narrowing of this width.
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn k(f64 x, tensor<i32, [4]> cells) → f64 {
    let _ mean ← cells[[0]] ÷ cells[[1]]
    return x + mean
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let kernel = fixture
        .kernel_requirements
        .kernels
        .iter()
        .find(|kernel| kernel.name == "k")
        .expect("kernel row exists");
    // The requirement is recorded, not erased: authored f64 and the f64 result
    // of i32 true division both appear as float/F64 carriers.
    assert!(
        kernel
            .target_reports
            .iter()
            .flat_map(|report| &report.widths)
            .any(|width| width.primitive == Primitive::Float && width.width == NumericWidth::F64),
        "authored and inferred f64 widths are recorded: {:?}",
        kernel.target_reports
    );
    // Rows exist for the portable targets only, in report order.
    assert_eq!(
        kernel
            .target_reports
            .iter()
            .map(|report| report.target)
            .collect::<Vec<_>>(),
        Target::DEVICE_TARGETS.to_vec(),
        "no CPU or CUDA refusal row exists to narrow f64"
    );
    for report in &kernel.target_reports {
        assert!(
            !report.admitted,
            "{:?}: {:?}",
            report.target, report.failures
        );
        // The refusal names the width by name; nothing else is refused.
        for failure in &report.failures {
            assert!(
                matches!(
                    failure,
                    KernelRequirementFailure::UnsupportedFloatWidth {
                        width: NumericWidth::F64,
                        ..
                    }
                ),
                "{:?}: only the f64 width is refused: {:?}",
                report.target,
                report.failures
            );
        }
    }
}

#[test]
fn an_unproven_store_is_checked_and_an_impossible_one_is_a_check_error() {
    // `src[[0]] * 3` may or may not fit `i32`: a checked store (ruling 18,
    // option F). `src[[0]] + 300` is at least 300, so no execution of that
    // `u8` store can fit: the fact fails the build instead.
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn maybe(tensor<i32, [4]> src) → void {
    mut i32 y ← 0
    y ← src[[0]] * 3
}
@ kernel
@ public
fn never(tensor<u8, [4]> src, mut tensor<u8, [4]> out) → void {
    out[[0]] ← src[[0]] + 300
}
main {}
",
    );
    let maybe = target_row(&fixture, "maybe", Target::MirMetal);
    assert_eq!(
        maybe
            .trapping_stores
            .iter()
            .map(|store| store.width)
            .collect::<Vec<_>>(),
        [NumericWidth::I32],
        "{:?}",
        maybe.failures
    );
    assert!(
        !maybe
            .failures
            .iter()
            .any(|failure| matches!(failure, KernelRequirementFailure::StoreOutOfRange { .. })),
        "{:?}",
        maybe.failures
    );
    assert_eq!(
        diagnostic_arg(&fixture, DiagnosticId::KernelTrappingStore, "width"),
        Some("u8"),
        "only the store no value of which fits is an error: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn exact_intermediate_beyond_32_bits_is_a_per_target_fact() {
    // `(left + right) / 2` over wrapping<i32> is 33 bits wide: exact in the
    // ether (ruling 17), so legal Faber; it needs a 64-bit lane, which Metal
    // computes in its carrier and every other target row refuses by name.
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn half(wrapping<i32> left, wrapping<i32> right) → bool {
    return (left + right) / 2 ≺ left
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    for target in Target::DEVICE_TARGETS {
        let row = target_row(&fixture, "half", target);
        if target.supports_wide_kernel_values() {
            assert!(row.admitted, "{target:?}: {:?}", row.failures);
            continue;
        }
        assert!(
            row.failures.iter().any(|failure| matches!(
                failure,
                KernelRequirementFailure::UnsupportedIntegerWidth {
                    width: NumericWidth::I64,
                    ..
                }
            )),
            "{target:?}: {:?}",
            row.failures
        );
    }
}

#[test]
fn carried_intermediates_are_keyed_by_expression_identity_not_source_span() {
    // The same wide intermediate analyzed twice, once behind an extra leading
    // comment that shifts every byte offset: the carried set is keyed by
    // expression `HirId`, so both spellings carry the same ids. A span-keyed
    // table would record different keys for the two spellings.
    let analyze = |offset: &str| {
        analyze_en(&format!(
            "{offset}@ kernel
@ public
fn half(wrapping<i32> left, wrapping<i32> right) → bool {{
    return (left + right) / 2 ≺ left
}}
main {{}}
"
        ))
    };
    let plain = analyze("");
    let shifted = analyze("# shift every byte offset\n");
    for fixture in [&plain, &shifted] {
        assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    }
    let carried = |fixture: &crate::test_support::AnalyzedFixture| {
        fixture
            .kernel_requirements
            .kernels
            .iter()
            .find(|kernel| kernel.name == "half")
            .expect("half requirement row")
            .carried_intermediates
            .clone()
    };
    let plain_carried = carried(&plain);
    assert_eq!(plain_carried.len(), 1, "{plain_carried:?}");
    assert_eq!(plain_carried, carried(&shifted));
}

#[test]
fn wide_intermediate_in_its_own_64_bit_type_is_native_on_metal_only() {
    // The masked sum is 33 bits wide and the expression is an `i64`: the
    // 64-bit lane is the expression's own type, so Metal computes it in a
    // `long` and admits it; WGSL and AMD have no 64-bit lane and refuse it.
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn sum(i64 left, i64 right) → i64 {
    return (left ∧ 4294967295) + (right ∧ 4294967295)
}

@ kernel
@ public
fn narrow(u32 left, u32 right) → u32 {
    return ((left ∧ 16777215) * (right ∧ 16777215)) / 1048576
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let metal = target_row(&fixture, "sum", Target::MirMetal);
    assert!(metal.admitted, "{:?}", metal.failures);
    for target in [Target::MirAmd] {
        let row = target_row(&fixture, "sum", target);
        assert!(!row.admitted, "{target:?} admitted a 64-bit lane");
    }
    // A narrow expression holding a 48-bit intermediate needs a widening:
    // Metal computes it in its 64-bit carrier, the other rows refuse it by name.
    for target in Target::DEVICE_TARGETS {
        let row = target_row(&fixture, "narrow", target);
        if target.supports_wide_kernel_values() {
            assert!(row.admitted, "{target:?}: {:?}", row.failures);
            continue;
        }
        assert!(
            row.failures.iter().any(|failure| matches!(
                failure,
                KernelRequirementFailure::UnsupportedIntegerWidth { .. }
            )),
            "{target:?}: {:?}",
            row.failures
        );
    }
}

#[test]
fn signed_gather_coordinates_fit_the_address_envelope() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn gather(tensor<i32, [4]> ids, tensor<f32, [8]> data, mut tensor<f32, [4]> out) → void {
    for from ids at [i] thread lane let row {
        out[[i]] ← data[[row]]
    }
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let row = target_row(&fixture, "gather", Target::MirMetal);
    assert!(row.admitted, "{:?}", row.failures);
}

/// The reported routed-MoE gather: an expert id loaded at runtime, converted
/// through a bounded saturating ranged integer, feeding a tensor gather. The
/// ranged policy's lane lowering exists, so no target row defers it and the
/// index is proven in range without a warning.
#[test]
fn ranged_saturating_dynamic_gather_is_admitted_on_metal() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn gather_dyn_i32(tensor<i32, [4]> idx, tensor<f32, [4, 8]> w, mut tensor<f32, [4]> out) → void {
    for from out at [t] thread lane let old {
        let trapping<i32, 0 ‥ 4> e ← idx[[t]] ↦ saturating<i32, 0 ‥ 4>
        out[[t]] ← w[[e, t]]
    }
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    assert!(
        !fixture.diagnostics.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::UnprovenKernelIndex)),
        "the ranged conversion proves the index: {:?}",
        fixture.diagnostics
    );
    for target in Target::DEVICE_TARGETS {
        let row = target_row(&fixture, "gather_dyn_i32", target);
        assert!(row.admitted, "{target:?}: {:?}", row.failures);
        assert!(row.failures.is_empty(), "{target:?}: {:?}", row.failures);
    }
    let metal = target_row(&fixture, "gather_dyn_i32", Target::MirMetal);
    assert!(
        metal.widths.iter().any(|width| width.policy
            == crate::passes::kernel_requirements::KernelNumericPolicy::SaturatingRanged),
        "the conversion records the ranged saturating policy: {:?}",
        metal.widths
    );
}

/// The broader trapping form: the same gather over an implicit store into
/// a trapping ranged cell rather than a `saturating` conversion. Metal emits
/// a run-time range guard for the checked store and faults when the loaded
/// id leaves the declared range, so its row admits the kernel; the device
/// targets that do not lower that guard keep their refusal.
#[test]
fn trapping_dynamic_gather_is_admitted_on_metal_with_its_guard_boundary() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn gather_dyn_i32(tensor<i32, [4]> idx, tensor<f32, [4, 8]> w, mut tensor<f32, [4]> out) → void {
    for from out at [t] thread lane let old {
        let trapping<i32, 0 ‥ 4> e ← idx[[t]]
        out[[t]] ← w[[e, t]]
    }
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    assert!(
        !fixture.diagnostics.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::UnprovenKernelIndex)),
        "the ranged store proves the index: {:?}",
        fixture.diagnostics
    );
    let metal = target_row(&fixture, "gather_dyn_i32", Target::MirMetal);
    assert!(metal.admitted, "Metal: {:?}", metal.failures);
    assert!(metal.failures.is_empty(), "Metal: {:?}", metal.failures);
    for target in [Target::MirAmd] {
        let row = target_row(&fixture, "gather_dyn_i32", target);
        assert!(
            row.failures.iter().any(|failure| matches!(
                failure,
                crate::passes::kernel_requirements::KernelRequirementFailure::CheckedStoreLoweringUnsupported { .. }
            )),
            "{target:?} keeps its checked-store refusal: {:?}",
            row.failures
        );
    }
}

/// The neighbour the fix must not open: the same gather over an un-ranged
/// `i32` expert id keeps its wide-intermediate refusal until its address-range
/// safety is established separately.
#[test]
fn unranged_dynamic_gather_keeps_its_wide_intermediate_refusal() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn gather_dyn_i32(tensor<i32, [4]> idx, tensor<f32, [4, 8]> w, mut tensor<f32, [4]> out) → void {
    for from out at [t] thread lane let old {
        let i32 e ← idx[[t]]
        out[[t]] ← w[[e, t]]
    }
}
main {}
",
    );
    assert!(
        has_diagnostic_identity(&fixture, "SEM008", DiagnosticId::KernelWideIntermediate),
        "the un-ranged index keeps its refusal: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn shape_metadata_recipe_places_no_wide_integer_requirement() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn expand_mask<size C>(tensor<f32, [5, 3, 1, C]> scores, tensor<f32, [1, C]> mask, mut tensor<f32, [5, 3, 1, C]> output, u32 id) → void {
    output ⇇ scores + mask.expanded(scores.shape())
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let row = target_row(&fixture, "expand_mask", Target::MirMetal);
    assert!(row.admitted, "{:?}", row.failures);
}

#[test]
fn tensor_addressing_does_not_hide_wide_coordinate_arithmetic() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn gather(tensor<i32, [4]> ids, tensor<f32, [8]> data, mut tensor<f32, [4]> out) → void {
    for from ids at [i] thread lane let row {
        out[[i]] ← data[[row * 4]]
    }
}
main {}
",
    );
    // The address stays on the 32-bit device index path: a 33-bit coordinate
    // is neither proven nor a value-width question.
    assert!(
        fixture.diagnostics.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::KernelExtentUnproven)),
        "{:?}",
        fixture.diagnostics
    );
    assert!(!target_row(&fixture, "gather", Target::MirMetal).admitted);
}

#[test]
fn remainder_accepts_a_positive_variable_divisor_but_not_a_possible_zero() {
    for (guard, admitted) in [("d ≻ 0", true), ("d ≽ 0", false)] {
        let fixture = analyze_en(&format!(
            r"
@ kernel
@ public
fn rem(i32 x, i32 d) → void {{
    if {guard} {{
        let i32 y ← x % d
    }}
}}
main {{}}
"
        ));
        let row = target_row(&fixture, "rem", Target::MirMetal);
        assert_eq!(row.admitted, admitted, "{:?}", row.failures);
    }
}

#[test]
fn scalar_clamps_preserve_portable_sampler_coordinate_bounds() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn sample<size H, size W>(tensor<f32, [H, W]> grid, i32 x, i32 y, i32 width, i32 height, i32 step) → f32 {
    let i32 cx ← (x ⊔ 0) ⊓ ((width ⊔ 1) - 1)
    let i32 cy ← (y ⊔ 0) ⊓ ((height ⊔ 1) - 1)
    if step ≻ 0 {
        let i32 qx ← cx / step
        let i32 qy ← cy / step
        let i32 x0 ← qx ⊓ ((width ⊔ 2) - 2)
        let i32 y0 ← qy ⊓ ((height ⊔ 2) - 2)
        return grid[[y0 + 1, x0 + 1]]
    }
    return 0.0
}
@ kernel
@ public
fn bad(i32 x) → i32 {
    return ((x ⊔ 0) + 1) * 3
}
",
    );
    let sample = target_row(&fixture, "sample", Target::MirMetal);
    assert!(sample.admitted, "{:?}", sample.failures);
    assert_eq!(
        sample.failures,
        [] as [crate::passes::kernel_requirements::KernelRequirementFailure; 0]
    );
    // `((x ⊔ 0) + 1) * 3` is 33 bits: legal Faber, so it is no longer an
    // out-of-range intermediate; it needs a 64-bit lane (Metal carries it, the
    // other targets refuse it by name) and its i32 return store is checked at
    // run time.
    let bad = target_row(&fixture, "bad", Target::MirMetal);
    assert!(bad.admitted, "{:?}", bad.failures);
    assert!(
        bad.trapping_stores
            .iter()
            .any(|store| store.width == NumericWidth::I32),
        "{bad:?}"
    );
    let wgsl = target_row(&fixture, "bad", Target::MirAmd);
    assert!(wgsl.failures.iter().any(|failure| matches!(
        failure,
        KernelRequirementFailure::UnsupportedIntegerWidth { .. }
    )));
    assert!(!wgsl.failures.iter().any(|failure| matches!(
        failure,
        KernelRequirementFailure::IntermediateOutOfRange { .. }
    )));
}

#[test]
fn grouped_reduction_keys_have_coordinate_facts_and_count_cells_keep_their_bound() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn grouped(tf32[6] a, tensor<i32, [6]> keys) → tf32[3] {
    return reduce via sum from a at [i] per [keys[i]]
}
@ kernel
@ public
fn too_many(tf32[65536, 65536] a) → tensor<i32, [1]> {
    return reduce via count from a at [i, j] per [0] thread lane let s { return s ≻ 0.0 }
}
",
    );
    let grouped = target_row(&fixture, "grouped", Target::MirMetal);
    assert!(grouped.admitted, "{:?}", grouped.failures);
    // A count over 2^32 cells can exceed `i32`: its store keeps the bound as
    // a run-time check.
    let too_many = target_row(&fixture, "too_many", Target::MirMetal);
    assert!(
        too_many
            .trapping_stores
            .iter()
            .any(|store| store.width == NumericWidth::I32),
        "{too_many:?}"
    );
}

#[test]
fn remainder_by_a_positive_size_class_parameter_is_provable() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn mod_kernel(i32 j, i32 span) → i32 {
    let i32 hf ← span
    return j % hf
}

@ kernel
@ public
fn control_kernel(i32 j, i32 k) → i32 {
    return j % k
}
",
    );

    let proven = target_row(&fixture, "mod_kernel", Target::MirAmd);
    assert!(proven.admitted, "{:?}", proven.failures);
    assert!(proven.failures.is_empty(), "{:?}", proven.failures);
    assert_eq!(proven.extent_conditions.len(), 1, "{proven:?}");
    let condition = &proven.extent_conditions[0];
    assert_eq!(condition.minimum, 1, "{condition:?}");
    assert!(
        matches!(condition.range.minimum, KernelRangeExpr::Parameter(_)),
        "{condition:?}"
    );
    assert!(
        matches!(condition.range.maximum, KernelRangeExpr::Parameter(_)),
        "{condition:?}"
    );

    let control = target_row(&fixture, "control_kernel", Target::MirAmd);
    assert!(!control.admitted);
    assert!(
        control.failures.iter().any(|failure| matches!(
            failure,
            KernelRequirementFailure::DivideByZeroPossible { .. }
        )),
        "{:?}",
        control.failures
    );
}

#[test]
fn division_by_a_positive_size_class_parameter_is_provable() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn div_kernel(i32 j, i32 span) → i32 {
    let i32 hf ← span
    return j / hf
}

@ kernel
@ public
fn control_kernel(i32 j, i32 k) → i32 {
    return j / k
}
",
    );

    let proven = target_row(&fixture, "div_kernel", Target::MirAmd);
    assert!(proven.admitted, "{:?}", proven.failures);
    assert!(proven.failures.is_empty(), "{:?}", proven.failures);
    assert_eq!(proven.extent_conditions.len(), 1, "{proven:?}");
    let condition = &proven.extent_conditions[0];
    assert_eq!(condition.minimum, 1, "{condition:?}");
    assert!(
        matches!(condition.range.minimum, KernelRangeExpr::Parameter(_)),
        "{condition:?}"
    );
    assert!(
        matches!(condition.range.maximum, KernelRangeExpr::Parameter(_)),
        "{condition:?}"
    );

    let control = target_row(&fixture, "control_kernel", Target::MirAmd);
    assert!(!control.admitted);
    assert!(
        control.failures.iter().any(|failure| matches!(
            failure,
            KernelRequirementFailure::DivideByZeroPossible { .. }
        )),
        "{:?}",
        control.failures
    );
}

#[test]
fn negative_divisor_uses_floor_quotient_for_constant_range_proofs() {
    let fixture = analyze_en(
        r#"
@ kernel
@ public
fn quotient() → i8 {
    return -255 / -2
}
main {}
"#,
    );

    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let quotient = target_row(&fixture, "quotient", Target::MirMetal);
    assert!(quotient.admitted, "{:?}", quotient.failures);
}

#[test]
fn lane_quotient_by_a_positive_size_class_parameter_is_provable() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn base_of<size H>(tensor<f32, [H]> dom, mut tensor<i32, [H]> out, i32 group) → void {
    for from dom at [h] thread lane let e {
        let i32 g ← group
        let i32 b ← h / g
        out[[h]] ← b
    }
}
main {}
",
    );
    let row = target_row(&fixture, "base_of", Target::MirAmd);
    for failure in &row.failures {
        assert!(
            !matches!(
                failure,
                KernelRequirementFailure::DivideByZeroPossible { .. }
                    | KernelRequirementFailure::UnsupportedIntegerRange { .. }
            ),
            "lane-coordinate quotient must be proven: {failure:?}"
        );
    }
    assert!(
        row.extent_conditions
            .iter()
            .any(|condition| matches!(condition.range.minimum, KernelRangeExpr::Parameter(_))),
        "the quotient pushes a launch-contract extent condition: {:?}",
        row.extent_conditions
    );
}

#[test]
fn constant_arguments_seed_a_private_kernel_callee() {
    let fixture = analyze_en(
        r"
@ kernel
fn helper(tensor<f32, [24]> clock, i32 base) → vector<f32, size 3> {
    return [clock[base + base], clock[base + base + 1], clock[base + base + 2]] ↦ vector<f32, size 3>
}

@ kernel
@ public
fn caller(tensor<f32, [24]> clock) → vector<f32, size 3> {
    return helper(clock, 8)
}
",
    );
    let helper = target_row(&fixture, "helper", Target::MirAmd);
    assert!(helper.admitted, "{:?}", helper.failures);
    let caller = target_row(&fixture, "caller", Target::MirAmd);
    assert!(caller.admitted, "{:?}", caller.failures);

    let dynamic = analyze_en(
        r"
@ kernel
fn helper(tensor<f32, [24]> clock, i32 base) → vector<f32, size 3> {
    return [clock[base + base], clock[base + base + 1], clock[base + base + 2]] ↦ vector<f32, size 3>
}

@ kernel
@ public
fn caller(tensor<f32, [24]> clock, i32 base) → vector<f32, size 3> {
    return helper(clock, base)
}
",
    );
    let helper = target_row(&dynamic, "helper", Target::MirAmd);
    assert!(!helper.admitted, "{:?}", helper.failures);
    assert!(
        helper.failures.iter().any(|failure| matches!(
            failure,
            KernelRequirementFailure::IntermediateOutOfRange { .. }
        )),
        "a runtime argument keeps the conservative row: {:?}",
        helper.failures
    );
}

#[test]
fn imported_const_call_argument_seeds_a_private_kernel_callee() {
    let fixture = analyze_en_with_params(
        r#"
import from "./params" params

@ kernel
fn helper(tensor<f32, [24]> clock, i32 base) → vector<f32, size 3> {
    return [clock[base + base], clock[base + base + 1], clock[base + base + 2]] ↦ vector<f32, size 3>
}

@ kernel
@ public
fn caller(tensor<f32, [24]> clock) → vector<f32, size 3> {
    return helper(clock, params.CLK_T_WHOLE)
}
"#,
        Some(crate::file_interface::InterfaceConstValue::Int(0)),
        Some(crate::file_interface::InterfaceConstValue::Int(1)),
    );
    let helper = target_row(&fixture, "helper", Target::MirAmd);
    assert!(helper.admitted, "{:?}", helper.failures);
    let caller = target_row(&fixture, "caller", Target::MirAmd);
    assert!(caller.admitted, "{:?}", caller.failures);

    let unfolded = analyze_en_with_params(
        r#"
import from "./params" params

@ kernel
fn helper(tensor<f32, [24]> clock, i32 base) → vector<f32, size 3> {
    return [clock[base + base], clock[base + base + 1], clock[base + base + 2]] ↦ vector<f32, size 3>
}

@ kernel
@ public
fn caller(tensor<f32, [24]> clock) → vector<f32, size 3> {
    return helper(clock, params.CLK_T_WHOLE)
}
"#,
        None,
        None,
    );
    let helper = target_row(&unfolded, "helper", Target::MirAmd);
    assert!(!helper.admitted, "{:?}", helper.failures);
    assert!(
        helper.failures.iter().any(|failure| matches!(
            failure,
            KernelRequirementFailure::IntermediateOutOfRange { .. }
        )),
        "an unfolded imported value keeps the conservative row: {:?}",
        helper.failures
    );
}

#[test]
fn module_const_call_argument_seeds_a_private_kernel_callee() {
    let fixture = analyze_en(
        r"
const i32 K = 4

@ kernel
fn helper(tensor<f32, [24]> clock, i32 base) → vector<f32, size 3> {
    return [clock[base + base], clock[base + base + 1], clock[base + base + 2]] ↦ vector<f32, size 3>
}

@ kernel
@ public
fn caller(tensor<f32, [24]> clock) → vector<f32, size 3> {
    return helper(clock, K + 4)
}
",
    );
    let helper = target_row(&fixture, "helper", Target::MirAmd);
    assert!(helper.admitted, "{:?}", helper.failures);
    let caller = target_row(&fixture, "caller", Target::MirAmd);
    assert!(caller.admitted, "{:?}", caller.failures);
}

#[test]
fn disagreeing_call_sites_merge_into_one_admitted_row() {
    let fixture = analyze_en_with_params(
        r#"
import from "./params" params

@ kernel
fn helper(tensor<f32, [24]> clock, i32 base) → vector<f32, size 3> {
    return [clock[base + base], clock[base + base + 1], clock[base + base + 2]] ↦ vector<f32, size 3>
}

@ kernel
@ public
fn caller_whole(tensor<f32, [24]> clock) → vector<f32, size 3> {
    return helper(clock, params.CLK_T_WHOLE)
}

@ kernel
@ public
fn caller_frac(tensor<f32, [24]> clock) → vector<f32, size 3> {
    return helper(clock, params.CLK_T_FRAC)
}
"#,
        Some(crate::file_interface::InterfaceConstValue::Int(0)),
        Some(crate::file_interface::InterfaceConstValue::Int(1)),
    );
    let helper = target_row(&fixture, "helper", Target::MirAmd);
    assert!(
        helper.admitted,
        "distinct constant tuples merge into one admitted row: {:?}",
        helper.failures
    );
}

#[test]
fn merge_seeded_target_report_intersects_failures_and_unions_requirements() {
    let span = Span::default();
    let exact = KernelWidthRequirement {
        span,
        primitive: Primitive::Int,
        width: NumericWidth::I32,
        policy: KernelNumericPolicy::Exact,
    };
    let wrapping = KernelWidthRequirement {
        policy: KernelNumericPolicy::Wrapping,
        ..exact.clone()
    };
    let extent = KernelExtentCondition {
        span,
        range: KernelValueRange {
            minimum: KernelRangeExpr::Constant(0),
            maximum: KernelRangeExpr::Constant(7),
        },
        minimum: 0,
        maximum: 7,
    };
    let store = KernelTrappingStore {
        span,
        width: NumericWidth::I32,
    };
    let conservative = KernelTargetRequirement {
        target: Target::MirAmd,
        admitted: true,
        recursive: false,
        callees: vec![DefId(11)],
        widths: vec![exact.clone()],
        extent_conditions: Vec::new(),
        trapping_stores: Vec::new(),
        failures: vec![KernelRequirementFailure::DivideByZeroPossible { span }],
    };
    let seed_a = KernelTargetRequirement {
        target: Target::MirAmd,
        admitted: false,
        recursive: false,
        callees: vec![DefId(21)],
        widths: vec![exact.clone(), wrapping.clone()],
        extent_conditions: vec![extent.clone()],
        trapping_stores: vec![store.clone()],
        failures: vec![
            KernelRequirementFailure::DivideByZeroPossible { span },
            KernelRequirementFailure::CalleeNotAdmitted { callee: DefId(3) },
        ],
    };
    let seed_b = KernelTargetRequirement {
        target: Target::MirAmd,
        admitted: false,
        recursive: false,
        callees: Vec::new(),
        widths: vec![exact.clone()],
        extent_conditions: Vec::new(),
        trapping_stores: Vec::new(),
        failures: vec![KernelRequirementFailure::DivideByZeroPossible { span }],
    };

    let merged = merge_seeded_target_report(&conservative, &[seed_a, seed_b]);

    assert_eq!(merged.target, Target::MirAmd);
    assert!(!merged.recursive);
    assert_eq!(merged.failures.len(), 1, "{:?}", merged.failures);
    assert!(matches!(
        merged.failures.first(),
        Some(KernelRequirementFailure::DivideByZeroPossible { .. })
    ));
    assert!(!merged.admitted, "a shared failure keeps the row closed");
    assert_eq!(merged.widths.len(), 2, "{:?}", merged.widths);
    assert!(merged.widths.contains(&exact));
    assert!(merged.widths.contains(&wrapping));
    assert_eq!(merged.extent_conditions, vec![extent]);
    assert_eq!(merged.trapping_stores, vec![store]);
    assert_eq!(merged.callees.first(), Some(&DefId(11)));
    assert!(merged.callees.contains(&DefId(21)));

    let range_failure = |minimum, maximum| KernelRequirementFailure::IntermediateOutOfRange {
        span,
        range: KernelValueRange {
            minimum: KernelRangeExpr::Constant(minimum),
            maximum: KernelRangeExpr::Constant(maximum),
        },
    };
    let range_report_a = KernelTargetRequirement {
        admitted: false,
        failures: vec![range_failure(8_000_000_000, 8_000_000_000)],
        ..conservative.clone()
    };
    let range_report_b = KernelTargetRequirement {
        admitted: false,
        failures: vec![range_failure(27_000_000_000, 27_000_000_000)],
        ..conservative.clone()
    };
    let merged_ranges =
        merge_seeded_target_report(&conservative, &[range_report_a, range_report_b]);
    assert!(
        !merged_ranges.admitted,
        "each specialization exceeds the envelope"
    );
    assert_eq!(
        merged_ranges.failures.len(),
        2,
        "retain both concrete ranges"
    );

    let clean = KernelTargetRequirement {
        admitted: true,
        failures: Vec::new(),
        ..conservative.clone()
    };
    let merged_clean = merge_seeded_target_report(&conservative, &[clean.clone(), clean]);
    assert!(merged_clean.admitted);
    assert_eq!(
        merged_clean.failures,
        [] as [crate::passes::kernel_requirements::KernelRequirementFailure; 0]
    );

    assert_eq!(
        merge_seeded_target_report(&conservative, &[]),
        conservative,
        "no seeded report leaves the conservative row alone"
    );
}

#[test]
fn out_of_range_specializations_with_different_ranges_keep_callee_closed() {
    let fixture = analyze_en(
        r"
@ kernel
fn helper(tensor<f32, [24]> clock, i32 base) → f32 {
    return clock[base * base * base]
}

@ kernel
@ public
fn caller_a(tensor<f32, [24]> clock) → f32 {
    return helper(clock, 2000)
}

@ kernel
@ public
fn caller_b(tensor<f32, [24]> clock) → f32 {
    return helper(clock, 3000)
}
",
    );
    let helper = target_row(&fixture, "helper", Target::MirAmd);
    assert!(
        !helper.admitted,
        "both specialized intermediate ranges exceed the envelope: {:?}",
        helper.failures
    );
    assert!(helper.failures.iter().any(|failure| matches!(
        failure,
        KernelRequirementFailure::IntermediateOutOfRange { .. }
    )));
}

#[test]
fn distinct_constant_tuples_merge_into_one_admitted_callee_row() {
    let fixture = analyze_en(
        r"
@ kernel
fn helper(tensor<f32, [24]> clock, i32 base) → vector<f32, size 3> {
    return [clock[base + base], clock[base + base + 1], clock[base + base + 2]] ↦ vector<f32, size 3>
}

@ kernel
@ public
fn caller_om(tensor<f32, [24]> clock) → vector<f32, size 3> {
    return helper(clock, 8)
}

@ kernel
@ public
fn caller_al(tensor<f32, [24]> clock) → vector<f32, size 3> {
    return helper(clock, 11)
}
",
    );
    let helper = target_row(&fixture, "helper", Target::MirAmd);
    assert!(helper.admitted, "{:?}", helper.failures);
    for caller in ["caller_om", "caller_al"] {
        let row = target_row(&fixture, caller, Target::MirAmd);
        assert!(row.admitted, "{caller}: {:?}", row.failures);
    }
}

#[test]
fn mixed_constant_and_dynamic_call_sites_keep_the_conservative_row_when_merging() {
    let fixture = analyze_en(
        r"
@ kernel
fn helper(tensor<f32, [24]> clock, i32 base) → vector<f32, size 3> {
    return [clock[base + base], clock[base + base + 1], clock[base + base + 2]] ↦ vector<f32, size 3>
}

@ kernel
@ public
fn caller_const(tensor<f32, [24]> clock) → vector<f32, size 3> {
    return helper(clock, 8)
}

@ kernel
@ public
fn caller_dynamic(tensor<f32, [24]> clock, i32 base) → vector<f32, size 3> {
    return helper(clock, base)
}
",
    );
    let helper = target_row(&fixture, "helper", Target::MirAmd);
    assert!(!helper.admitted, "{:?}", helper.failures);
    assert!(
        helper.failures.iter().any(|failure| matches!(
            failure,
            KernelRequirementFailure::IntermediateOutOfRange { .. }
        )),
        "one non-constant argument keeps the conservative row: {:?}",
        helper.failures
    );
}

#[test]
fn size_name_read_in_a_kernel_is_an_i32_extent_not_a_wide_integer() {
    // A size name read in a kernel body is in the lane-coordinate carrier
    // (`i32`), bounded by the launch extent: it composes with the lane
    // binders in a guard, in arithmetic stored to an `i32`, and as a float.
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn edges<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [H, W]> dst) → void {
    for from src at [i, j] thread lane let c {
        mut f32 r ← c
        if j ≽ W - 2 then r ← r + 1000.0
        if i ≡ H - 1 then r ← r + 10.0
        let i32 q ← (j * 3) ⊓ (W - 2)
        dst[[i, j]] ← r + (q ↦ f32) + (W ↦ f32)
    }
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let row = target_row(&fixture, "edges", Target::MirAmd);
    assert!(
        row.admitted,
        "a size read is no 64-bit value, so even a 32-bit target admits it: {:?}",
        row.failures
    );
}

#[test]
fn stepped_size_generic_ranges_keep_lane_and_extent_bounds() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn part_f2<size N, size P, size K>(
    tensor<f32, [K]> gpx,
    tensor<f32, [N, K]> gpw,
    mut tensor<f32, [N, P]> gpo
) → void {
    for from gpo at [i, p] thread lane let e {
        let i32 stride ← P
        let i32 kn ← K
        mut f32 acc ← 0.0
        for range p ‥ kn step stride let k {
            if k ≺ kn {
                acc ← acc + gpw[[i, k]] * gpx[[k]]
                let i32 extended ← k + P + P
                let i32 remainder ← (k + P) % P
            }
        }
        gpo[[i, p]] ← acc
    }
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    assert!(
        !fixture.diagnostics.iter().any(|error| matches!(
            error.diagnostic_id,
            Some(DiagnosticId::KernelExtentUnproven | DiagnosticId::UnprovenKernelIndex)
        )),
        "the stepped range and tensor indexes are proven: {:?}",
        fixture.diagnostics
    );
    for target in [Target::MirMetal] {
        let report = target_row(&fixture, "part_f2", target);
        assert!(report.admitted, "{target:?}: {:?}", report.failures);
        assert!(
            report.extent_conditions.iter().any(|condition| {
                condition.minimum == i128::from(i32::MIN)
                    && condition.maximum == i128::from(i32::MAX)
            }),
            "generic-to-i32 fits and symbolic address/intermediate fits are launch conditions for {target:?}: {report:?}"
        );
    }
}

#[test]
fn stepped_size_generic_range_with_unordered_endpoints_keeps_index_warning() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn part_f2<size N, size P, size K>(
    tensor<f32, [K]> gpx,
    tensor<f32, [N, K]> gpw,
    mut tensor<f32, [N, P]> gpo
) → void {
    for from gpo at [i, p] thread lane let e {
        let i32 stride ← P
        let i32 kn ← K
        mut f32 acc ← 0.0
        for range p ‥ kn step stride let k {
            acc ← acc + gpw[[i, k]] * gpx[[k]]
            let i32 extended ← k + P + P
            let i32 remainder ← (k + P) % P
        }
        gpo[[i, p]] ← acc
    }
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    assert_eq!(
        fixture
            .diagnostics
            .iter()
            .filter(|error| error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::UnprovenKernelIndex))
            .count(),
        2,
        "the descending walk can start beyond K: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn lane_extent_remainder_and_generic_sum_keep_symbolic_bounds() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn lane_math<size K, size H>(
    tensor<f32, [K, H]> input,
    mut tensor<i32, [K, H]> output
) → void {
    for from input at [qd, h] thread lane let value {
        let i32 extended ← qd + H + H
        let i32 remainder ← qd % H
        output[[qd, h]] ← remainder
    }
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let row = target_row(&fixture, "lane_math", Target::MirMetal);
    assert!(row.admitted, "{:?}", row.failures);
    assert!(
        row.extent_conditions
            .iter()
            .any(|condition| condition.range.maximum != condition.range.minimum),
        "symbolic sums and remainder bounds are retained: {row:?}"
    );
    assert!(
        !fixture.diagnostics.iter().any(|error| matches!(
            error.diagnostic_id,
            Some(DiagnosticId::KernelExtentUnproven | DiagnosticId::UnprovenKernelIndex)
        )),
        "the lane extent proves the divisor and indexes: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn a_run_time_range_step_keeps_the_unit_step_bounds() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn run_time_step<size K>(tensor<f32, [K]> input, i32 step) → void {
    for range 0 ‥ K step step let k {
        let f32 value ← input[[k]]
    }
}
main {}
",
    );
    // A non-positive step fails the range's run-time check before the first
    // iteration, so the binder keeps the unit-step bounds for any step.
    let step = target_row(&fixture, "run_time_step", Target::MirMetal);
    assert!(
        !step.failures.iter().any(|failure| matches!(
            failure,
            KernelRequirementFailure::UnsupportedIntegerRange { .. }
        )),
        "a run-time step does not leave the binder unbounded: {:?}",
        step.failures
    );
    assert!(
        !fixture.diagnostics.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::KernelExtentUnproven)),
        "a run-time step is not an unproven extent: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn range_membership_refines_kernel_integer_parameter_bounds() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn inclusive(i32 ji, i32 group_size) → i32 {
    if group_size ∈ 1 … 4096 {
        let i32 g ← (ji / group_size) ∧ 4095
        return g
    }
    return 0
}

@ kernel
@ public
fn half_open(i32 ji, i32 group_size) → i32 {
    if group_size ∈ 1 ‥ 4096 {
        let i32 g ← (ji / group_size) ∧ 4095
        return g
    }
    return 0
}

@ kernel
@ public
fn stepped(i32 ji, i32 group_size) → i32 {
    if group_size ∈ 1 … 4096 step 2 {
        let i32 g ← (ji / group_size) ∧ 4095
        return g
    }
    return 0
}

@ kernel
@ public
fn not_in_else(i32 ji, i32 group_size) → i32 {
    if group_size ∉ 1 … 4096 {
        return 0
    } else {
        let i32 g ← (ji / group_size) ∧ 4095
        return g
    }
    return 0
}

@ kernel
@ public
fn negated_else(i32 ji, i32 group_size) → i32 {
    if ¬ (group_size ∈ 1 … 4096) {
        return 0
    } else {
        let i32 g ← (ji / group_size) ∧ 4095
        return g
    }
    return 0
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    assert!(
        !has_diagnostic_identity(&fixture, "SEM008", DiagnosticId::KernelExtentUnproven),
        "range membership must prove the guarded extent: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn range_membership_does_not_refine_values_outside_the_range() {
    for source in [
        r"
@ kernel
@ public
fn unguarded(i32 ji, i32 group_size) → i32 {
    let i32 g ← (ji / group_size) ∧ 4095
    return g
}
main {}
",
        r"
@ kernel
@ public
fn else_branch(i32 ji, i32 group_size) → i32 {
    if group_size ∈ 1 … 4096 {
        return 0
    } else {
        let i32 g ← (ji / group_size) ∧ 4095
        return g
    }
    return 0
}
main {}
",
    ] {
        let fixture = analyze_en(source);
        assert!(
            has_diagnostic_identity(&fixture, "SEM008", DiagnosticId::KernelExtentUnproven),
            "unguarded or out-of-range values must retain the unproven extent diagnostic: {:?}",
            fixture.diagnostics
        );
    }
}

#[test]
fn end_and_divisor_proofs_stay_conservative_without_lane_facts() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn bad_end<size K>(tensor<f32, [K]> input, i32 p) → void {
    let i32 kn ← K
    for range p ‥ kn + 1 let k {
        let f32 value ← input[[k]]
    }
}

@ kernel
@ public
fn bad_divisor<size H>(tensor<f32, [H]> input, i32 qd) → i32 {
    let i32 result ← qd % H
    return result
}
main {}
",
    );
    let index_warnings = fixture
        .diagnostics
        .iter()
        .filter(|error| {
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnprovenKernelIndex)
        })
        .count();
    assert!(
        index_warnings >= 1,
        "the end-past-tensor index retains WARN033: {:?}",
        fixture.diagnostics
    );
    for target in [Target::MirMetal] {
        let divisor = target_row(&fixture, "bad_divisor", target);
        assert!(
            divisor.failures.iter().any(|failure| matches!(
                failure,
                KernelRequirementFailure::DivideByZeroPossible { .. }
            )),
            "an extent outside a lane domain may be zero on {target:?}: {:?}",
            divisor.failures
        );
    }
}

#[test]
fn unscoped_size_extent_keeps_zero_possible() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn bad_divisor<size H>(tensor<f32, [H]> input) → i32 {
    let i32 result ← 9 % H
    return result
}
main {}
",
    );
    let row = target_row(&fixture, "bad_divisor", Target::MirMetal);
    assert!(row.failures.iter().any(|failure| matches!(
        failure,
        KernelRequirementFailure::DivideByZeroPossible { .. }
    )));
}

fn kernel_slice_issues(source: &str) -> usize {
    let fixture = analyze_en(source);
    fixture
        .diagnostics
        .iter()
        .filter(|diag| {
            diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::KernelSliceUnprovenTypeMismatch)
        })
        .count()
}

#[test]
fn kernel_range_slice_bindings_are_admitted_for_proven_accesses() {
    let source = r"
@ kernel
fn pick(tensor<f32, [2, 8]> src, mut tensor<f32, [2]> out) → void {
    for from out at [i] thread lane let value {
        let _ row ← src[[i, 0 ‥ 8]]
        let _ stepped ← src[[i, 1 ‥ 8 step 2]]
        let vf32[4] v ← [value, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>
        let vf32[2] pair ← v[0 ‥ 2]
        out[[i]] ← row[[0]] + row[[1]] + stepped[[0]] + pair[0]
    }
}
";
    let fixture = analyze_en(source);
    assert!(
        fixture.diagnostics.iter().all(|diag| !diag.is_error()),
        "{:?}",
        fixture.diagnostics
    );
    assert_eq!(kernel_slice_issues(source), 0);
}

#[test]
fn kernel_range_slice_refuses_a_size_generic_base() {
    let source = r"
@ kernel
fn pick<size N>(tensor<f32, [N, 8]> src, mut tensor<f32, [1]> out) → void {
    let _ row ← src[[0, 0 ‥ 8]]
    out[[0]] ← row[[0]]
}
";
    assert!(kernel_slice_issues(source) > 0);
}

#[test]
fn kernel_range_slice_refuses_an_unproven_access_and_dropped_coordinate() {
    let access = r"
@ kernel
fn pick(tensor<f32, [2, 8]> src, signed p, mut tensor<f32, [1]> out) → void {
    let _ row ← src[[0, 0 ‥ 8]]
    out[[0]] ← row[[p]]
}
";
    assert!(kernel_slice_issues(access) > 0);
    let dropped = r"
@ kernel
fn pick(tensor<f32, [2, 8]> src, signed p, mut tensor<f32, [1]> out) → void {
    let _ row ← src[[p, 0 ‥ 8]]
    out[[0]] ← row[[0]]
}
";
    assert!(kernel_slice_issues(dropped) > 0);
}

#[test]
fn kernel_range_slice_refuses_helper_use_and_a_mut_binding() {
    let helper = r"
fn consume(tensor<f32, [8]> row) → f32 { row[0] }
@ kernel
fn pick(tensor<f32, [2, 8]> src, mut tensor<f32, [1]> out) → void {
    let _ row ← src[[0, 0 ‥ 8]]
    out[[0]] ← consume(row)
}
";
    assert!(kernel_slice_issues(helper) > 0);
    let mutable = r"
@ kernel
fn pick(tensor<f32, [2, 8]> src, mut tensor<f32, [1]> out) → void {
    mut _ row ← src[[0, 0 ‥ 8]]
    out[[0]] ← row[[0]]
}
";
    assert!(kernel_slice_issues(mutable) > 0);
}

#[test]
fn witness_ranged_apud_binder_propagates_symbolic_range_to_extent_conditions() {
    let fixture = analyze_en(
        r"
@ kernel
@ public
fn shift<size N>(tensor<f32, [N]> src, mut tensor<f32, [N]> dst) → void {
    for from src at [i] thread lane let value {
        let i32 next ← i + 1
        if next ≺ N {
            dst[[i]] ← src[[next]]
        } else {
            dst[[i]] ← value
        }
    }
}
main {}
",
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let row = target_row(&fixture, "shift", Target::MirMetal);
    assert!(row.admitted, "{:?}", row.failures);
    assert!(
        row.extent_conditions.iter().any(|condition| {
            condition.range.minimum == KernelRangeExpr::Constant(0)
                && matches!(
                    &condition.range.maximum,
                    KernelRangeExpr::Subtract(lhs, rhs)
                        if matches!(lhs.as_ref(), KernelRangeExpr::Shape(_))
                            && **rhs == KernelRangeExpr::Constant(1)
                )
        }),
        "witness-ranged apud binder `i: trapping<i32, 0 ‥ N>` must propagate symbolic bounds `0 .. N - 1` into KernelExtentCondition: {row:?}"
    );
}

#[test]
fn inner_counted_loop_preserves_invariant_mut_local_ranges_and_widens_mutated() {
    let invariant = analyze_en(
        r"
@ kernel
@ public
fn invariant_across_inner_loop<size N>(
    tensor<i32, [N]> idx,
    tensor<f32, [10, 2]> ph,
    mut tensor<f32, [N]> out
) → void {
    for from idx at [i] thread lane let raw {
        mut i32 k ← raw
        if k ≺ 0 {
            k ← 0
        }
        if k ≽ 10 {
            k ← 9
        }
        mut f32 acc ← 0.0
        for exclusive 8 let g {
            acc ← acc + 0.5 * (g ↦ f32)
        }
        out[[i]] ← acc + ph[[k, 0]]
    }
}
main {}
",
    );
    assert!(invariant.is_ok(), "{:?}", invariant.diagnostics);
    assert!(
        !has_diagnostic_identity(&invariant, "SEM008", DiagnosticId::KernelWideIntermediate),
        "non-mutated clamped local must keep its 0..9 range across the inner loop: {:?}",
        invariant.diagnostics
    );

    let outer_while_with_inner_for = analyze_en(
        r"
@ kernel
@ public
fn outer_while_inner_for<size N>(
    tensor<i32, [N]> src,
    tensor<f32, [10, 2]> ph,
    mut tensor<f32, [N]> out
) → void {
    for from src at [i] thread lane let s {
        mut i32 p ← 0
        mut f32 acc ← 0.0
        while p ≺ 10 {
            if p ≺ 0 {
                p ← 0
            }
            let f32 rate ← ph[[p, 0]]
            mut f32 vi ← 1.0
            for exclusive 8 let g {
                vi ← 0.5 * (vi + rate)
            }
            acc ← acc + vi
            p ← p + 1
            if p ≺ 10 {
                acc ← acc + ph[[p, 1]]
            }
        }
        out[[i]] ← acc
    }
}
main {}
",
    );
    assert!(
        outer_while_with_inner_for.is_ok(),
        "{:?}",
        outer_while_with_inner_for.diagnostics
    );

    let mutated = analyze_en(
        r"
@ kernel
@ public
fn mutated_inside_inner_loop<size N>(
    tensor<i32, [N]> idx,
    tensor<f32, [10, 2]> ph,
    mut tensor<f32, [N]> out
) → void {
    for from idx at [i] thread lane let raw {
        mut i32 k ← 0
        for exclusive 8 let g {
            k ← k + g
        }
        out[[i]] ← ph[[k, 0]]
    }
}
main {}
",
    );
    assert!(
        has_diagnostic_identity(&mutated, "SEM008", DiagnosticId::KernelWideIntermediate),
        "variable mutated inside the inner loop must still be widened: {:?}",
        mutated.diagnostics
    );
}

#[test]
fn top_of_kernel_assert_and_require_seed_coordinate_and_loop_bounds() {
    let proven = analyze_en(
        r#"
@ kernel
@ public
fn attn_strides<size H, size QD>(
    tensor<f32, [H]> scale,
    tensor<f32, [QD]> q,
    trapping<i32, 1 … 960> dh,
    mut tensor<f32, [H]> out
) → void ⇥ string {
    assert H ∈ 1 … 4096
    require H * dh ≡ QD throw "qd mismatch"
    for from scale at [h] thread lane let s {
        mut f32 acc ← 0.0
        for exclusive H let peer {
            let i32 prod_h ← h * dh
            let i32 prod_p ← peer * dh
            acc ← acc + s + ((prod_h + prod_p) ↦ f32) + (q[[0]] * 0.0)
        }
        out[[h]] ← acc
    }
}
main {}
"#,
    );
    let proven_kernel = proven
        .kernel_requirements
        .kernels
        .iter()
        .find(|kernel| kernel.name == "attn_strides")
        .expect("attn_strides requirement row");
    assert!(
        proven_kernel.carried_intermediates.is_empty(),
        "top-of-kernel assert/require + ranged scalar must prove `h * dh` and `peer * dh` in i32 without carried intermediates: {:?}",
        proven_kernel.carried_intermediates
    );
    for target in Target::DEVICE_TARGETS {
        let row = target_row(&proven, "attn_strides", target);
        assert!(
            row.extent_conditions.is_empty(),
            "{target:?} row should have zero extent_conditions when `H ∈ 1 … 4096`: {:?}",
            row.extent_conditions
        );
        assert!(
            !row.failures.iter().any(|failure| matches!(
                failure,
                KernelRequirementFailure::IntermediateOutOfRange { .. }
                    | KernelRequirementFailure::UnsupportedIntegerRange { .. }
            )),
            "{target:?} row should see bounded `h * dh` inside i32 without wide carrier or overflow: {:?}",
            row.failures
        );
    }

    let unbounded = analyze_en(
        r#"
@ kernel
@ public
fn attn_strides_unbounded<size H>(
    tensor<f32, [H]> scale,
    trapping<i32, 1 … 960> dh,
    mut tensor<f32, [H]> out
) → void {
    for from scale at [h] thread lane let s {
        let i32 prod ← h * dh
        out[[h]] ← s + (prod ↦ f32)
    }
}
main {}
"#,
    );
    for target in Target::DEVICE_TARGETS {
        let row = target_row(&unbounded, "attn_strides_unbounded", target);
        assert!(
            !row.extent_conditions.is_empty(),
            "without top-of-kernel `assert H ∈ 1 … 4096`, {target:?} must retain extent_conditions on `h * dh`"
        );
    }
}

#[test]
fn prelaunch_prefix_stops_at_tacet_and_range_local() {
    for prefix in ["pass", "let range<i32> window ← n ‥ n"] {
        let source = format!(
            r#"
@ kernel
@ public
fn guarded(i32 n) → i32 {{
    {prefix}
    assert 1 % n ≻ 0
    return 0
}}
main {{}}
"#
        );
        let fixture = analyze_en(&source);
        assert!(
            target_row(&fixture, "guarded", Target::MirMetal)
                .failures
                .iter()
                .any(|f| matches!(f, KernelRequirementFailure::DivideByZeroPossible { .. })),
            "prefix {prefix}: {:?}",
            target_row(&fixture, "guarded", Target::MirMetal).failures
        );
    }
}

#[test]
fn prelaunch_panic_guard_only_skips_extracted_shape() {
    for (body, extracted) in [
        ("panic \"bad\"", true),
        ("panic \"bad\"\n        pass", false),
    ] {
        let source = format!(
            r#"
@ kernel
@ public
fn guarded() → d64 {{
    if (90000000000 ↦ d64) * (90000000000 ↦ d64) * (90000000000 ↦ d64) ≻ 0 {{
        {body}
    }}
    return 0 ↦ d64
}}
main {{}}
"#
        );
        let fixture = analyze_en(&source);
        assert_eq!(
            has_diagnostic_identity(&fixture, "SEM008", DiagnosticId::KernelWideIntermediate),
            !extracted,
            "body {body}: {:?}",
            fixture.diagnostics
        );
    }
}

#[test]
fn prelaunch_trailing_local_is_still_checked_on_device() {
    let fixture = analyze_en(
        r#"
@ kernel
@ public
fn guarded(i32 n) → i32 {
    assert n ≻ 0
    let i32 quotient ← 1 % (n - n)
    return quotient
}
main {}
"#,
    );
    let report = target_row(&fixture, "guarded", Target::MirMetal);
    assert!(
        report
            .failures
            .iter()
            .any(|f| matches!(f, KernelRequirementFailure::DivideByZeroPossible { .. })),
        "{:?}",
        report.failures
    );
}

#[test]
fn routed_u32_matrix_product_analysis() {
    let case = include_str!(
        "../../../../corpus/behavior/device-programs/unmasked-runtime-sized-routed-u32-matrix-product/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout")
        .unwrap()
        .0;
    let fixture = analyze_en(source);
    let errors: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn prelaunch_barrier_corpus_reports_only_expected_error() {
    for case in [
        include_str!(
            "../../../../corpus/behavior/kernel-requirements/prelaunch-stops-at-pass/main.fab"
        ),
        include_str!(
            "../../../../corpus/behavior/kernel-requirements/prelaunch-stops-at-range-local/main.fab"
        ),
    ] {
        let fixture = analyze_en(case.split_once("+++ faber\n").unwrap().1);
        let errors: Vec<_> = fixture
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .collect();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(
            has_diagnostic_identity(&fixture, "SEM008", DiagnosticId::KernelWideIntermediate),
            "{errors:?}"
        );
    }
}

#[test]
fn wrapping_u64_splitmix_round_corpus_case_is_admitted() {
    // The lane value's right shift, xor and multiply stay in the destination
    // wrapping word, so the splitmix round is not an unproven extent.
    let case = include_str!(
        "../../../../corpus/behavior/kernel-wide-integer/wrapping-u64-splitmix-round-is-ring-arithmetic/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    let source = source.split_once("+++ text stdout").unwrap().0;
    let fixture = analyze_en(source);
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    assert!(
        !has_diagnostic_identity(&fixture, "SEM008", DiagnosticId::KernelExtentUnproven),
        "{:?}",
        fixture.diagnostics
    );
    let metal = target_row(&fixture, "k_mix", Target::MirMetal);
    assert!(metal.admitted, "{:?}", metal.failures);
}

#[test]
fn wide_integer_corpus_cases_analyze_for_clif() {
    for case in [
        include_str!(
            "../../../../corpus/behavior/kernel-wide-integer/wrapping-u64-splitmix-round-is-ring-arithmetic/main.fab"
        ),
        include_str!(
            "../../../../corpus/behavior/kernel-wide-integer/u64-product-beyond-i64-computes-in-ulong-lanes/main.fab"
        ),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let source = source.split_once("+++ text stdout").unwrap().0;
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
                .expect("load English locale pack"),
        );
        let fixture = analyze_source_with_config(source, config);
        assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    }
}

#[test]
fn size_generic_lane_hash_proves_its_thread_lane_extent() {
    let case = include_str!("../../../../corpus/reference/kernel/wrapping-u32-lane-hash.fab");
    let faber = case
        .split_once("+++ faber\n")
        .expect("faber section")
        .1
        .split("\n+++ text")
        .next()
        .expect("faber body");
    let fixture = analyze_en(faber);
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    assert!(
        !fixture.diagnostics.iter().any(|error| matches!(
            error.diagnostic_id,
            Some(DiagnosticId::KernelExtentUnproven | DiagnosticId::UnprovenKernelIndex)
        )),
        "the size-generic lane extent and the wrapping-word shifts are proven: {:?}",
        fixture.diagnostics
    );
    for target in [Target::MirMetal] {
        let row = target_row(&fixture, "stages", target);
        assert!(row.admitted, "{target:?}: {:?}", row.failures);
        assert!(
            row.extent_conditions.iter().any(|condition| {
                matches!(
                    &condition.range.maximum,
                    KernelRangeExpr::Add(..) | KernelRangeExpr::Shape(_)
                )
            }),
            "the symbolic size extent stays a launch condition for {target:?}: {row:?}"
        );
    }
}

#[path = "kernel_requirements_conversion_test.rs"]
mod conversion_test;

#[test]
fn reference_lockstep_lane_head_ranges() {
    let case = include_str!("../../../../corpus/reference/keyword/itera/filum-lockstep-head.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    let fixture = analyze_en(source);
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    for name in [
        "aligned_first",
        "range_first",
        "plain_aligned_first",
        "plain_range_first",
    ] {
        let row = target_row(&fixture, name, Target::MirMetal);
        assert!(
            !row.failures.iter().any(|failure| matches!(
                failure,
                KernelRequirementFailure::UnsupportedIntegerRange { .. }
            )),
            "{name}: {:?}",
            row.failures
        );
    }
}

#[test]
fn never_kernel_guard_proves_nonzero_only_without_recovery() {
    for (catch, division_may_fail) in [("panic err", false), ("pass", true)] {
        let fixture = analyze_en(&format!(
            r#"
@ kernel
fn stop_now() → never ⇥ string {{ throw "zero" }}

@ kernel
@ public
fn quotient(i32 x, i32 n) → void {{
    if n ≼ 0 {{ stop_now() }} catch err {{ {catch} }}
    let i32 quotient_value ← x % n
}}
main {{}}
"#,
        ));
        if !division_may_fail {
            assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
        }
        let row = target_row(&fixture, "quotient", Target::MirMetal);
        assert_eq!(
            row.failures
                .iter()
                .any(|f| matches!(f, KernelRequirementFailure::DivideByZeroPossible { .. })),
            division_may_fail,
            "{:?}",
            row.failures
        );
    }
}

#[test]
fn kernel_range_slice_refuses_unrepresentable_step() {
    let source = r"
@ kernel
fn pick(tensor<f32, [2, 8]> src, mut tensor<f32, [1]> out) → void {
    let _ row ← src[[0, 0 ‥ 8 step 9223372036854775808]]
    out[[0]] ← row[[0]]
}
";
    assert!(kernel_slice_issues(source) > 0);

    for window in ["9223372036854775808 ‥ 8", "0 ‥ 8 step 0", "0 ‥ 8 step -1"] {
        let source = format!(
            r"
@ kernel
fn pick(tensor<f32, [2, 8]> src, mut tensor<f32, [1]> out) → void {{
    let _ row ← src[[0, {window}]]
    out[[0]] ← row[[0]]
}}
"
        );
        assert!(kernel_slice_issues(&source) > 0, "window: {window}");
    }
}

#[test]
fn neutral_kernel_facts_derive_exact_device_target_reports() {
    use crate::passes::kernel_requirements::{
        KernelWideIntermediate, derive_module_device_target_reports, extract_kernel_neutral_facts,
    };

    let source = r"
@ nucleum
@ publica
functio helper(tensor<u64, [4]> input, varia tensor<u64, [4]> output) → vacuum {
    itera ex input apud [i] sit value {
        output[i] ← value
    }
}

@ nucleum
@ publica
functio caller(tensor<u64, [4]> input, varia tensor<u64, [4]> output) → vacuum {
    helper(input, varia output)
}

@ nucleum
@ publica
functio trapper(tensor<i32, [4]> input, varia tensor<i8, [4]> output) → vacuum {
    itera ex input apud [i] sit value {
        output[i] ← value
    }
}
";
    let fixture = analyze_source_la(source);
    let original = &fixture.kernel_requirements;
    assert_eq!(original.kernels.len(), 3, "{:?}", fixture.diagnostics);

    let extracted: Vec<_> = original
        .kernels
        .iter()
        .map(|kernel| {
            (
                kernel.def_id,
                extract_kernel_neutral_facts(&kernel.target_reports),
            )
        })
        .collect();
    let refs: Vec<_> = extracted
        .iter()
        .map(|(def_id, facts)| (*def_id, facts))
        .collect();
    let derived = derive_module_device_target_reports(&refs);

    for kernel in &original.kernels {
        let rederived = derived.get(&kernel.def_id).expect("derived target rows");
        if kernel.name == "caller" {
            // `propagate_callee_requirements` appends callee widths without re-running
            // `supports_width` on them, whereas target-neutral derivation evaluates
            // every width carried by the kernel row uniformly.
            assert_eq!(rederived.len(), kernel.target_reports.len());
            for (derived_row, orig_row) in rederived.iter().zip(&kernel.target_reports) {
                assert_eq!(derived_row.target, orig_row.target);
                assert_eq!(derived_row.admitted, orig_row.admitted);
                assert_eq!(derived_row.recursive, orig_row.recursive);
                assert_eq!(derived_row.callees, orig_row.callees);
                assert_eq!(derived_row.widths, orig_row.widths);
                assert_eq!(derived_row.extent_conditions, orig_row.extent_conditions);
                assert_eq!(derived_row.trapping_stores, orig_row.trapping_stores);
                for orig_failure in &orig_row.failures {
                    assert!(
                        derived_row.failures.contains(orig_failure),
                        "missing original failure {orig_failure:?} in {derived_row:?}"
                    );
                }
            }
        } else {
            assert_eq!(
                rederived, &kernel.target_reports,
                "post-decode derivation must recover exact device admission rows for {}",
                kernel.name
            );
        }
    }

    // Verify native vs non-native U64 wide-intermediate recovery explicitly.
    let span = Span::new(10, 20);
    for native in [true, false] {
        let facts = crate::passes::kernel_requirements::KernelNeutralFacts {
            wide_intermediates: vec![KernelWideIntermediate {
                span,
                width: NumericWidth::U64,
                native,
            }],
            ..Default::default()
        };
        let rows = crate::passes::kernel_requirements::derive_device_target_reports(&facts);
        let recovered = extract_kernel_neutral_facts(&rows);
        assert_eq!(recovered.wide_intermediates, facts.wide_intermediates);
        assert_eq!(
            crate::passes::kernel_requirements::derive_device_target_reports(&recovered),
            rows
        );
    }
}
