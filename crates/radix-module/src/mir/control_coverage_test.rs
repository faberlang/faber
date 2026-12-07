//! Control-flow lowering behavior: the kernel `⊥` default and the grouped
//! (`per [...]`) grid reduction with its key-read proof.
//!
//! Each test analyzes real source and lowers a kernel, checking the MIR
//! structure or the named refusal. Refusals are asserted by `issue`, never by
//! message text.

use crate::codegen::Target;
use crate::driver::{AnalyzedModule, Config, Session};
use crate::mir::{KernelLowering, MirError, MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_mir::dump::dump_program;

fn english(source: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{source}")
}

fn analyze(source: &str) -> AnalyzedModule {
    analyze_prepared_program_name(
        &Session::new(Config::default().with_target(Target::HirTypeScript)),
        "control-coverage.fab",
        &english(source),
    )
    .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"))
}

fn lower(source: &str, kernel_lowering: KernelLowering) -> Result<String, Vec<MirError>> {
    let unit = analyze(source);
    let options = MirLoweringOptions { kernel_lowering, ..Default::default() };
    lower_analyzed_unit(unit.application_view(), options).map(|lowered| dump_program(lowered.validated.program()))
}

fn issues(errors: &[MirError]) -> Vec<&str> {
    errors.iter().map(|error| error.issue.as_str()).collect()
}

#[test]
fn do_batch_and_do_all_lower_to_identical_mir() {
    for (prefix, suffix) in [
        ("", ""),
        ("mut bool first ← true for ∞ while first { first ← false", "}"),
    ] {
        let batch_source = format!("main {{ {prefix} do batch {{ pass }} catch err {{ pass }} {suffix} }}");
        let all_source = format!("main {{ {prefix} do all {{ pass }} catch err {{ pass }} {suffix} }}");
        let batch = lower(&batch_source, KernelLowering::Host)
            .unwrap_or_else(|errors| panic!("batch lowering failed: {errors:?}"));
        let all = lower(&all_source, KernelLowering::Host)
            .unwrap_or_else(|errors| panic!("legacy all lowering failed: {errors:?}"));
        assert_eq!(batch, all, "both modifier spellings share MIR for prefix {prefix:?}");
    }
}

const CALL_DEFAULT_KERNEL: &str = r"
@ kernel
@ public
fn k(tensor<f32, [_]> src, mut tensor<f32, [_]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← src.get([i + 1]) ⊥ 0.0
    }
}
main {}
";

const CALL_DEFAULT_RANK2_KERNEL: &str = r"
@ kernel
@ public
fn k(tensor<f32, [_, _]> src, mut tensor<f32, [_, _]> dst) → void {
    for from src at [i, j] thread lane let v {
        dst[[i, j]] ← src.get([i, j + 1]) ⊥ 0.0
    }
}
main {}
";

#[test]
fn kernel_call_default_snapshots_device_coordinates_once() {
    for source in [CALL_DEFAULT_KERNEL, CALL_DEFAULT_RANK2_KERNEL] {
        let dump = lower(source, KernelLowering::Device).unwrap_or_else(|errors| panic!("{errors:?}"));
        assert_eq!(
            dump.matches("const int 1").count(),
            1,
            "coordinate arithmetic must be evaluated once:\n{dump}"
        );
        let arithmetic = dump
            .lines()
            .find(|line| line.contains("+ const int 1"))
            .expect("coordinate");
        let computed = arithmetic.trim().split(" = ").next().unwrap();
        let snapshot_line = dump
            .lines()
            .find(|line| line.contains(&format!("= {computed}:")))
            .expect("snapshot");
        let snapshot = snapshot_line.trim().split(" = ").next().unwrap();
        assert!(
            dump.contains(&format!("{snapshot} >= const int 0")),
            "bounds must use snapshot:\n{dump}"
        );
        let branch = dump.find(&format!("{snapshot} >= const int 0")).unwrap();
        let after_check = &dump[branch..];
        assert!(
            after_check.contains(&format!("[{snapshot}]")) || after_check.contains(&format!("+ {snapshot}:")),
            "read must use snapshot:\n{dump}"
        );
    }
}

#[test]
fn kernel_call_default_checks_negative_shift_before_device_read() {
    let source = CALL_DEFAULT_KERNEL.replace("i + 1", "i - 1");
    let dump = lower(&source, KernelLowering::Device).unwrap_or_else(|errors| panic!("{errors:?}"));
    assert_eq!(dump.matches("- const int 1").count(), 1, "{dump}");
    assert!(dump.contains(">= const int 0"), "{dump}");
    assert!(dump.contains("branch"), "{dump}");
}

#[test]
fn kernel_call_default_snapshots_mutable_coordinate() {
    for source in [CALL_DEFAULT_KERNEL, CALL_DEFAULT_RANK2_KERNEL] {
        let source = source
            .replace(
                "dst[[i]] ← src.get([i + 1])",
                "mut i32 coordinate ← 0\n        coordinate ← 1\n        dst[[i]] ← src.get([coordinate])",
            )
            .replace(
                "dst[[i, j]] ← src.get([i, j + 1])",
                "mut i32 coordinate ← 0\n        coordinate ← 1\n        dst[[i, j]] ← src.get([i, coordinate])",
            );
        let dump = lower(&source, KernelLowering::Device).unwrap_or_else(|errors| panic!("{errors:?}"));
        let assignment = dump
            .lines()
            .find(|line| line.contains("= const int 1:"))
            .expect("mutation");
        let local = assignment.trim().split(" = ").next().unwrap();
        let snapshot_line = dump
            .lines()
            .find(|line| line.contains(&format!("= {local}:")))
            .expect("snapshot");
        let snapshot = snapshot_line.trim().split(" = ").next().unwrap();
        assert!(snapshot.starts_with('%'), "expected temporary snapshot:\n{dump}");
        assert!(dump.contains(&format!("{snapshot} >= const int 0")), "{dump}");
        assert!(dump.contains(&format!("{snapshot} < %")), "{dump}");
        assert!(
            dump.contains(&format!("[{snapshot}]")) || dump.contains(&format!("+ {snapshot}:")),
            "{dump}"
        );
    }
}

#[test]
fn kernel_call_default_evaluates_rank_two_coordinates_in_order_once() {
    let source = CALL_DEFAULT_RANK2_KERNEL.replace("src.get([i, j + 1])", "src.get([i + 2, j + 1])");
    let dump = lower(&source, KernelLowering::Device).unwrap_or_else(|errors| panic!("{errors:?}"));
    assert_eq!(dump.matches("+ const int 2").count(), 1, "{dump}");
    assert_eq!(dump.matches("+ const int 1").count(), 1, "{dump}");
    assert!(dump.find("+ const int 2") < dump.find("+ const int 1"), "{dump}");
}

#[test]
fn kernel_call_default_selects_by_range_on_device_and_host() {
    for source in [CALL_DEFAULT_KERNEL, CALL_DEFAULT_RANK2_KERNEL] {
        for lowering in [KernelLowering::Device, KernelLowering::Host] {
            let dump = lower(source, lowering).unwrap_or_else(|errors| panic!("{lowering:?}: {errors:?}"));
            assert!(dump.contains("branch"), "{lowering:?}:\n{dump}");
        }
    }
}

#[test]
fn kernel_call_default_handles_float_power_once_and_keeps_the_default_lazy() {
    let source = r"
@ kernel
@ public
fn k(f32 base, f32 exponent, mut tensor<f32, [1]> out) → void {
    out[[0]] ← base.power(exponent) ⊥ 987654.0
}
main {}
";
    let dump = lower(source, KernelLowering::Device).unwrap_or_else(|errors| panic!("{errors:?}"));
    assert!(
        dump.contains("branch"),
        "the float power special cases form CFG branches:\n{dump}"
    );
    assert!(
        dump.contains("log"),
        "the general finite path retains the MIR log/exp recipe:\n{dump}"
    );
    assert!(
        dump.contains("const float NaN"),
        "unordered operands retain IEEE NaN results:\n{dump}"
    );
    assert!(
        dump.contains("const float inf"),
        "overflow paths retain IEEE infinity results:\n{dump}"
    );
    assert!(
        !dump.contains("987654"),
        "the total float-power path does not lower its lazy default:\n{dump}"
    );
}

#[test]
fn kernel_call_default_evaluates_float_power_operands_in_receiver_order_once() {
    let source = r"
@ kernel
fn base_value() → f32 { return 2.125 }
@ kernel
fn exponent_value() → f32 { return 3.25 }
@ kernel
@ public
fn k() → f32 {
    return base_value().power(exponent_value()) ⊥ 987654.0
}
main {}
";
    let dump = lower(source, KernelLowering::Device).unwrap_or_else(|errors| panic!("{errors:?}"));
    let base = dump
        .find("const float 2.125")
        .expect("receiver value in MIR");
    let exponent = dump
        .find("const float 3.25")
        .expect("argument value in MIR");
    assert!(base < exponent, "receiver is evaluated before argument:\n{dump}");
    assert_eq!(
        dump.matches("const float 2.125").count(),
        1,
        "receiver is lowered once:\n{dump}"
    );
    assert_eq!(dump.matches("const float 3.25").count(), 1, "argument is lowered once:\n{dump}");
    assert!(!dump.contains("987654"), "default is lazy:\n{dump}");
}

#[test]
fn kernel_call_default_still_refuses_unrelated_handled_calls() {
    let source = r"
@ kernel
@ public
fn k(i32 base, i32 exponent) → i32 {
    return base.power(exponent) ⊥ 17
}
main {}
";
    let errors = lower(source, KernelLowering::Device).expect_err("integer power has a real alternate exit");
    assert!(issues(&errors).contains(&"kernel_call_default_pending"), "{errors:?}");
}

#[test]
fn kernel_call_default_refuses_fallible_power_operands() {
    for expression in ["bad().power(exponent)", "base.power(bad())"] {
        let source = format!(
            r#"
@ kernel
fn bad() → f32 ⇥ string {{ throw "bad" }}
@ kernel
@ public
fn k(f32 base, f32 exponent) → f32 ⇥ string {{
    return {expression} ⊥ 17.0
}}
main {{}}
"#
        );
        let errors = lower(&source, KernelLowering::Device).expect_err("fallible operand must not escape its default");
        assert!(issues(&errors).contains(&"kernel_call_default_pending"), "{errors:?}");
    }
}

#[test]
fn kernel_call_default_refuses_unproven_power_operand_calls() {
    let source = r"
@ kernel
fn computed(f32 v) → f32 { return v + 2.0 }
@ kernel
@ public
fn k(f32 base, f32 exponent) → f32 {
    return computed(base).power(exponent) ⊥ 17.0
}
main {}
";
    let errors = lower(source, KernelLowering::Device).expect_err("compound function body is not proven total");
    assert!(issues(&errors).contains(&"kernel_call_default_pending"), "{errors:?}");
}

/// The A2 flood kernels handle `power` defaults whose operands are compound
/// total float expressions: a `sin` call over arithmetic, arithmetic over a
/// member read, and a constant vector lane. Each lowers once, in order, with
/// the lazy default not emitted.
#[test]
fn kernel_call_default_lowers_compound_total_power_operands() {
    let source = r#"
class P {
    let f32 flip_power
    let f32 flip_duration
}

@ kernel
@ public
fn flip_rate(P p, f32 t) → f32 {
    return 2.0 * ((3.0 * t / p.flip_duration).sin().power(2.0 * p.flip_power) ⊥ 987654.0)
}

@ kernel
@ public
fn finish(vector<f32, size 4> s) → f32 {
    return s[0].power(4.0 ÷ 3.0) ⊥ 987654.0
}
main {}
"#;
    let dump = lower(source, KernelLowering::Device).unwrap_or_else(|errors| panic!("{errors:?}"));
    assert!(dump.contains("sin"), "the compound receiver lowers its sin call:\n{dump}");
    assert!(
        dump.matches("const float 3.0").count() == 1,
        "the receiver arithmetic lowers once:\n{dump}"
    );
    assert!(
        dump.contains("lane"),
        "the constant vector lane lowers as a static projection:\n{dump}"
    );
    assert!(
        !dump.contains("987654"),
        "the total float-power path does not lower its lazy default:\n{dump}"
    );
}

/// The alternate exit of a checked tensor-read default: the out-of-range arm
/// and only it evaluates the default, once, after the bounds branch.
#[test]
fn kernel_call_default_alternate_exit_evaluates_the_default_once_on_the_out_of_range_arm() {
    for lowering in [KernelLowering::Device, KernelLowering::Host] {
        let dump = lower(CALL_DEFAULT_KERNEL, lowering).unwrap_or_else(|errors| panic!("{lowering:?}: {errors:?}"));
        assert!(dump.contains("branch"), "{lowering:?} lowers a bounds branch:\n{dump}");
        assert_eq!(
            dump.matches("const float 0").count(),
            1,
            "{lowering:?}: the default 0.0 lowers exactly once, on the alternate arm:\n{dump}"
        );
        let branch = dump.find("branch").expect("bounds branch");
        let default = dump.find("const float 0").expect("default constant");
        assert!(
            branch < default,
            "{lowering:?}: the default is emitted on the alternate arm, after the bounds branch:\n{dump}"
        );
    }
}

/// A failable call under a total method is still refused: the `sin` call's
/// error-conversion arm keeps the receiver outside the admitted proof.
#[test]
fn kernel_call_default_refuses_fallible_operands_under_total_methods() {
    let source = r#"
@ kernel
fn bad() → f32 ⇥ string {{ throw "bad" }}
@ kernel
@ public
fn k(f32 exponent) → f32 ⇥ string {{
    return bad().sin().power(exponent) ⊥ 17.0
}}
main {{}}
"#;
    let errors = lower(&source, KernelLowering::Device).expect_err("a failable receiver stays outside the proof");
    assert!(issues(&errors).contains(&"kernel_call_default_pending"), "{errors:?}");
}

const GROUPED_KERNEL: &str = r"
@ kernel
@ public
fn k(tensor<f32, [32]> weights, tensor<i32, [32]> rows, tensor<i32, [32]> cols, mut tensor<f32, [2, 3]> out) → void {
    let tensor<f32, [2, 3]> grouped ← reduce via sum from weights at [i] per [rows[i], cols[i]] thread lane let s { return s }
    out ⇇ grouped
}
main {}
";

#[test]
fn grouped_grid_reduction_lowers_one_key_function_per_result_axis() {
    let dump = lower(GROUPED_KERNEL, KernelLowering::Device).unwrap_or_else(|errors| panic!("{errors:?}"));
    assert!(dump.contains("filum_reduce op=sum form=grid"), "{dump}");
}

#[test]
fn grouped_grid_reduction_by_the_loop_coordinates_lowers() {
    let source = r"
@ kernel
@ public
fn k(tensor<f32, [2, 2, 32]> cube, mut tensor<f32, [2, 2]> out) → void {
    let tensor<f32, [2, 2]> grouped ← reduce via sum from cube at [i, j, l] per [i, j] thread lane let s { return s }
    out ⇇ grouped
}
main {}
";
    let dump = lower(source, KernelLowering::Device).unwrap_or_else(|errors| panic!("{errors:?}"));
    assert!(dump.contains("filum_reduce op=sum form=grid"), "{dump}");
}

fn unproven_key_kernel(key: &str, key_param: &str, source_shape: &str, coordinates: &str) -> String {
    format!(
        r"
@ kernel
@ public
fn k(tensor<f32, {source_shape}> weights, {key_param} rows, mut tensor<f32, [2]> out) → void {{
    let tensor<f32, [2]> grouped ← reduce via sum from weights at {coordinates} per [{key}] thread lane let s {{ return s }}
    out ⇇ grouped
}}
main {{}}
"
    )
}

#[test]
fn grouped_key_read_whose_axis_differs_from_the_source_axis_is_refused_by_name() {
    // `rows` has 32 entries; the key reads it with the second source axis (64).
    let source = unproven_key_kernel("rows[j]", "tensor<i32, [32]>", "[32, 64]", "[i, j]");
    let errors = lower(&source, KernelLowering::Device).expect_err("the key read is not proven in range");
    assert!(
        issues(&errors).contains(&"grouped_grid_reduction_key_index_unproven"),
        "{errors:?}"
    );
}

#[test]
fn grouped_key_read_with_a_computed_index_is_refused_by_name() {
    let source = unproven_key_kernel("rows[i + 1]", "tensor<i32, [32]>", "[32]", "[i]");
    let errors = lower(&source, KernelLowering::Device).expect_err("the key read is not proven in range");
    assert!(
        issues(&errors).contains(&"grouped_grid_reduction_key_index_unproven"),
        "{errors:?}"
    );
}

#[test]
fn grouped_key_read_through_a_key_tensor_of_another_extent_is_refused_by_name() {
    let source = unproven_key_kernel("rows[i]", "tensor<i32, [64]>", "[32]", "[i]");
    let errors = lower(&source, KernelLowering::Device).expect_err("the key read is not proven in range");
    assert!(
        issues(&errors).contains(&"grouped_grid_reduction_key_index_unproven"),
        "{errors:?}"
    );
}

#[test]
fn a_thread_first_reduction_in_a_value_function_is_refused_by_name() {
    let source = r"
@ kernel
@ public
fn k(tensor<f32, [32]> a) → f32 ∪ none {
    return reduce via first from a at [i] thread lane let s { return s ≻ 0.5 }
}
main {}
";
    let errors = lower(source, KernelLowering::Device).expect_err("a `thread` first reduction has no device lowering");
    assert!(issues(&errors).contains(&"first_reduce_device_unsupported"), "{errors:?}");
}

#[test]
fn kernel_call_default_rank_two_shift_bounds_both_axes_and_reads_row_major() {
    // The shifted-coordinate rank-two read of
    // `behavior/kernel-call-default/rank-two-shifted-coordinates`: both shifted
    // coordinates take the bounds check and the in-range read recomposes the
    // row-major linear index from the snapshots, not from the loop locals.
    let source = r"
@ kernel
@ public
fn gather(tensor<f32, [2, 3]> src, mut tensor<f32, [2, 3]> out) → void {
    for from src at [i, j] thread lane let v {
        out[[i, j]] ← src.get([i + 1, j + 1]) ⊥ 99.0
    }
}
main {}
";
    let unit = analyze(source);
    let options = MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() };
    let lowered = lower_analyzed_unit(unit.application_view(), options).unwrap_or_else(|errors| panic!("{errors:?}"));
    let ids = lowered
        .validated
        .program()
        .functions
        .iter()
        .map(|function| function.id)
        .collect();
    let folded = radix_kir_lower::fold_validated_device_program(&lowered.validated, &ids)
        .expect("static shape folding must accept the shifted read");
    let dump = dump_program(folded.program());
    assert_eq!(
        dump,
        dump_program(lowered.validated.program()),
        "shape folding must leave this kernel unchanged"
    );
    // Capture identifiers rather than pinning allocation or type-table numbering.
    // Repeated captures require the checked snapshots to feed the guarded read.
    let pattern = r"    %?rem = _?lane % const int 3: ty#?lane_ty
    %?div = _?lane / const int 3: ty#?lane_ty
    _?i = %?div: ty#?local_ty
    _?j = %?rem: ty#?local_ty
    _?value = _?src[_?lane]: ty#?float_ty
    %?out_mul = _?i * const int 3: ty#?index_ty
    %?out_index = %?out_mul + _?j: ty#?index_ty
    %?i_plus = _?i + const int 1: ty#?index_ty
    %?i_snap = %?i_plus: ty#?index_ty
    %?j_plus = _?j + const int 1: ty#?index_ty
    %?j_snap = %?j_plus: ty#?index_ty
    %?i_nonneg = %?i_snap >= const int 0: ty#?bool_ty
    %?i_upper = %?i_snap < const int 2: ty#?bool_ty
    %?i_ok = %?i_nonneg and %?i_upper: ty#?bool_ty
    %?j_nonneg = %?j_snap >= const int 0: ty#?bool_ty
    %?j_upper = %?j_snap < const int 3: ty#?bool_ty
    %?j_ok = %?j_nonneg and %?j_upper: ty#?bool_ty
    %?in_range = %?i_ok and %?j_ok: ty#?bool_ty
    branch %?in_range bb?read bb?default";
    let mut captures = std::collections::HashMap::new();
    let params = r"  params:
    _?src: ty#?src_ty
    _?out: ty#?out_ty
    _?lane: ty#?lane_ty";
    assert!(match_mir_lines(&dump, params, &mut captures), "kernel parameters:\n{dump}");
    assert!(match_mir_lines(&dump, pattern, &mut captures), "shifted bounds:\n{dump}");
    let arms = r"  bb?read:
    %?read_mul = %?i_snap * const int 3: ty#?index_ty
    %?read_index = %?read_mul + %?j_snap: ty#?index_ty
    %?result = _?src[%?read_index]: ty#?float_ty
    goto bb?join
  bb?default:
    %?fallback = const float 99.0: ty#?float_ty
    %?result = %?fallback: ty#?float_ty
    goto bb?join
  bb?join:
    _?out[%?out_index] = %?result: ty#?float_ty";
    assert!(
        match_mir_lines(&dump, arms, &mut captures),
        "guarded read and fallback:\n{dump}"
    );
    // Demonstrate that the captured relationships, not just the opcode sequence,
    // reject a read using the wrong axis and a branch with swapped successors.
    let wrong_axis = dump.replace(
        &format!("%{} + %{}:", captures["read_mul"], captures["j_snap"]),
        &format!("%{} + %{}:", captures["read_mul"], captures["i_snap"]),
    );
    assert_ne!(wrong_axis, dump);
    assert!(!match_mir_lines(&wrong_axis, arms, &mut captures.clone()));
    let swapped = dump.replace(
        &format!(
            "branch %{} bb{} bb{}",
            captures["in_range"], captures["read"], captures["default"]
        ),
        &format!(
            "branch %{} bb{} bb{}",
            captures["in_range"], captures["default"], captures["read"]
        ),
    );
    assert_ne!(swapped, dump);
    let mut swapped_captures = std::collections::HashMap::new();
    assert!(match_mir_lines(&swapped, params, &mut swapped_captures));
    assert!(match_mir_lines(&swapped, pattern, &mut swapped_captures));
    assert!(!match_mir_lines(&swapped, arms, &mut swapped_captures));
}

// `?name` captures a decimal MIR identifier; repeated names must agree.
fn match_mir_lines<'a>(
    dump: &'a str,
    pattern: &str,
    captures: &mut std::collections::HashMap<String, &'a str>,
) -> bool {
    let lines: Vec<_> = dump.lines().collect();
    let expected: Vec<_> = pattern.lines().collect();
    for window in lines.windows(expected.len()) {
        let mut candidate = captures.clone();
        let matched = window.iter().zip(&expected).all(|(line, pattern)| {
            let (mut actual, mut spec) = (*line, *pattern);
            while let Some((literal, rest)) = spec.split_once('?') {
                let Some(tail) = actual.strip_prefix(literal) else {
                    return false;
                };
                let name_len = rest
                    .bytes()
                    .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
                    .count();
                let number_len = tail.bytes().take_while(u8::is_ascii_digit).count();
                if name_len == 0 || number_len == 0 {
                    return false;
                }
                let (name, rest) = rest.split_at(name_len);
                let (number, tail) = tail.split_at(number_len);
                if let Some(previous) = candidate.insert(name.to_owned(), number) {
                    if previous != number {
                        return false;
                    }
                }
                actual = tail;
                spec = rest;
            }
            actual == spec
        });
        if matched {
            *captures = candidate;
            return true;
        }
    }
    false
}

#[test]
fn shifted_rank_two_read_lowers_through_device_kir() {
    check_shifted_rank_two_kir(
        include_str!("../../../../corpus/behavior/kernel-call-default/rank-two-shifted-coordinates/main.fab"),
        &[[21.0, 22.0, 99.0, 99.0, 99.0, 99.0]],
    );
}

#[test]
fn shifted_rank_two_axes_lower_through_device_kir() {
    check_shifted_rank_two_kir(
        include_str!("../../../../corpus/behavior/kernel-call-default/rank-two-shifted-axes/main.fab"),
        &[
            [20.0, 21.0, 22.0, 99.0, 99.0, 99.0],
            [11.0, 12.0, 88.0, 21.0, 22.0, 88.0],
        ],
    );
}

// Exercises the actual corpus kernels through KIR and native code, without the
// CPU session's dispatch, binding, or output formatting.
fn check_shifted_rank_two_kir(case: &str, expected: &[[f32; 6]]) {
    let source = case
        .split_once("+++ faber\n")
        .expect("faber section")
        .1
        .split_once("+++ text stdout")
        .expect("stdout section")
        .0;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("device lowering validates");
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program materializes");
    let (position, unit) = device
        .kernels
        .iter()
        .enumerate()
        .find(|(_, unit)| matches!(unit.plan, radix_kir_lower::CollectionKernelPlan::LaneGrid { .. }))
        .expect("lane grid");
    let emission = &emissions[position];
    let context = lowered.validated.validation();
    let radix_kir_lower::CollectionKernelPlan::LaneGrid {
        source_resource,
        rank,
        nested_workgroup,
        group_outer_axes: None,
        ..
    } = &unit.plan
    else {
        unreachable!()
    };
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: &unit.entry,
        function: &emission.function,
        signature: &emission.signature,
        context,
        domain: *source_resource,
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &lowered.validated.program().functions,
        recoverable: &[],
        checked_slots: &[],
    };
    let program = radix_kir_lower::lane::lower_lane_kernel(
        &kernel,
        &radix_kir::Target::cranelift(),
        lowered.device_function_metadata[&unit.function].tier,
        radix_kir::Determinism::Bounded,
    )
    .expect("lane KIR lowers");
    let stage = radix_kir_clif::kir::compile_lane_stage(&program, &radix_kir::Target::cranelift(), 0)
        .expect("compile lane stage");
    use radix_kir::param::BoundParam;
    use radix_kir::printer::BindingSource;
    use radix_kir_clif::abi::{PackedArgRepr, STATUS_KIND, STATUS_OK};
    let input = [10.0_f32, 11.0, 12.0, 20.0, 21.0, 22.0];
    let initial = [0.0_f32; 6];
    let mut outputs = vec![initial; expected.len()];
    for chunks in [&[(0, 3), (3, 6)][..], &[(0, 6)][..], &[(0, 2), (2, 5), (5, 6)][..]] {
        outputs.fill(initial);
        let rows: Vec<_> = stage
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::Param(BoundParam::Buffer { name, .. }) if name == "b0" => {
                    PackedArgRepr { read: input.as_ptr().cast(), scratch: std::ptr::null_mut(), len: 24, element: 0 }
                }
                BindingSource::Param(BoundParam::Buffer { name, .. }) => {
                    let index: usize = name
                        .strip_prefix('b')
                        .expect("buffer name")
                        .parse()
                        .expect("buffer index");
                    PackedArgRepr {
                        read: initial.as_ptr().cast(),
                        scratch: outputs[index - 1].as_mut_ptr().cast(),
                        len: 24,
                        element: 4,
                    }
                }
                other => panic!("unexpected binding {other:?}"),
            })
            .collect();
        for &(start, end) in chunks {
            let mut status = [u32::MAX; 3];
            // SAFETY: rows point to live buffers of the indicated length; the
            // writable scratch buffers are disjoint and live through each call.
            unsafe { (stage.entry())(start, end, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
            assert_eq!(status[STATUS_KIND], STATUS_OK, "{status:?}");
        }
        assert_eq!(outputs, expected, "chunks: {chunks:?}");
    }
}

#[test]
fn static_empty_shift_corpus_lowers() {
    let fixture = include_str!("../../../../corpus/behavior/tensor-shift/static-empty-whole-tensor/main.fab");
    let source = fixture
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout\n")
        .unwrap()
        .0;
    lower(source, KernelLowering::Device).unwrap_or_else(|errors| panic!("{errors:?}"));
}

#[test]
fn private_shift_kernel_host_call_is_refused() {
    let fixture = include_str!("../../../../corpus/behavior/tensor-shift/static-empty-whole-tensor/main.fab");
    let source = fixture
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout\n")
        .unwrap()
        .0;
    let session = || Session::new(Config::default().with_target(Target::HirTypeScript));
    // `main` launches all three kernels, so the case as written must analyze
    // and each kernel must be `@ public`.
    analyze_prepared_program_name(&session(), "public-shift.fab", &english(&source))
        .unwrap_or_else(|errors| panic!("the public corpus case must analyze: {errors:?}"));
    for kernel in ["empty_first", "empty_last", "nonempty"] {
        let public = format!("@ public\nkernel {kernel}");
        let private = source.replacen(&public, &format!("kernel {kernel}"), 1);
        assert_ne!(private, source, "the corpus case declares {kernel} public");
        let errors = analyze_prepared_program_name(&session(), "private-shift.fab", &english(&private))
            .err()
            .unwrap_or_else(|| panic!("private kernel {kernel} host call must be refused"));
        assert!(
            errors
                .iter()
                .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::KernelPrivateHostCall)),
            "{kernel}: {errors:?}"
        );
    }
}

#[test]
fn lane_math_refusal_advice_fixture_lowers_to_device_mir() {
    let fixture = include_str!("../../../../corpus/device/lane-kir-refusals/main.fab");
    let (_, source) = fixture.split_once("+++ faber\n").expect("fixture section");
    let dump =
        lower(source, KernelLowering::Device).unwrap_or_else(|errors| panic!("device fixture must lower: {errors:?}"));
    assert!(dump.contains("fma"), "{dump}");
    assert!(dump.contains("expm1"), "{dump}");
}
