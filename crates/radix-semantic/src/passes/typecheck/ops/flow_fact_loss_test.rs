//! Semantic tests for `W0074` (`KernelConversionFactLost`) and `W0075`
//! (`KernelFlowFactLost`) across `Default`, `relaxed`, and `unsafe` kernels.

use crate::locale::LocalePack;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use crate::{SemanticErrorKind, WarningKind};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("installed en pack should load")
}

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    analyze_source_with_config(source, config)
}

fn fact_loss_hits(
    source: &str,
    id: DiagnosticId,
    kind: WarningKind,
) -> Vec<(DiagnosticId, Option<String>)> {
    let analysis = analyze_en(source);
    let errors: Vec<_> = analysis
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .collect();
    assert!(
        errors.is_empty(),
        "expected no hard semantic errors, got: {errors:?}\nsource:\n{source}"
    );
    analysis
        .diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(id))
        .map(|diag| {
            assert_eq!(diag.kind, SemanticErrorKind::Warning(kind));
            assert!(!diag.is_error(), "fact-loss lint must never be an error");
            let subject = diag
                .args
                .iter()
                .find(|arg| arg.name == "subject")
                .map(|arg| arg.value.clone());
            (id, subject)
        })
        .collect()
}

#[test]
fn conversion_fallback_on_size_param_warns_across_all_kernel_tiers() {
    for tier in ["", " relaxed", " unsafe"] {
        let source = format!(
            r"@ kernel{tier}
@ public
fn probe<size C>(tensor<f32, [C]> xs) → i32 {{
    let i32 c_len ← C ↦ i32 ⊥ 0
    return c_len
}}"
        );
        let conv_hits = fact_loss_hits(
            &source,
            DiagnosticId::KernelConversionFactLost,
            WarningKind::KernelConversionFactLost,
        );
        assert_eq!(
            conv_hits,
            vec![(
                DiagnosticId::KernelConversionFactLost,
                Some("C".to_string())
            )],
            "expected W0074 on C ↦ i32 ⊥ 0 for kernel tier `{tier}`"
        );
    }
}

#[test]
fn lossy_wrapping_and_saturating_conversions_warn_in_kernel() {
    let source = r"@ kernel
@ public
fn lossy_convs<size C>(tensor<f32, [C]> xs, i32 bounded) → i32 {
    assert bounded ∈ 0 ‥ 100
    let wrapping<i32> w_imp ← C
    let wrapping<i32> w_exp ← C ↦ wrapping<i32>
    let saturating<i32> s_exp ← bounded ↦ saturating<i32>
    return (w_imp ↦ i32) + (w_exp ↦ i32) + (s_exp ↦ i32)
}";
    let conv_hits = fact_loss_hits(
        source,
        DiagnosticId::KernelConversionFactLost,
        WarningKind::KernelConversionFactLost,
    );
    assert_eq!(
        conv_hits,
        vec![
            (
                DiagnosticId::KernelConversionFactLost,
                Some("C".to_string())
            ),
            (
                DiagnosticId::KernelConversionFactLost,
                Some("C".to_string())
            ),
            (
                DiagnosticId::KernelConversionFactLost,
                Some("bounded".to_string()),
            ),
        ]
    );
}

#[test]
fn asserted_direct_size_bind_and_unbounded_fallback_stay_silent() {
    let source = r"@ kernel
@ public
fn clean_binds<size C>(tensor<f32, [C]> xs, i64 raw) → i32 {
    assert C ∈ 1 ‥ 16777215
    let i32 c_len ← C
    let i32 clamped_raw ← raw ↦ i32 ⊥ 0
    return c_len + clamped_raw
}";
    let conv_hits = fact_loss_hits(
        source,
        DiagnosticId::KernelConversionFactLost,
        WarningKind::KernelConversionFactLost,
    );
    assert!(conv_hits.is_empty(), "unexpected W0074: {conv_hits:?}");
}

#[test]
fn degrading_axis_linked_or_index_used_local_warns_across_tiers() {
    for tier in ["", " relaxed", " unsafe"] {
        let mut_store = format!(
            r"@ kernel{tier}
@ public
fn degrade_axis_store<size C>(tensor<f32, [C]> xs, i32 unk) → f32 {{
    assert C ∈ 1 ‥ 1024
    mut i32 idx ← C - 1
    idx ← unk
    return xs[[0]]
}}"
        );
        let hits = fact_loss_hits(
            &mut_store,
            DiagnosticId::KernelFlowFactLost,
            WarningKind::KernelFlowFactLost,
        );
        assert_eq!(
            hits,
            vec![(DiagnosticId::KernelFlowFactLost, Some("idx".to_string()))],
            "expected W0075 for axis-linked mut store on tier `{tier}`"
        );

        let if_join = format!(
            r"@ kernel{tier}
@ public
fn degrade_if_join<size C>(tensor<f32, [C]> xs, i32 unk, bool flag) → f32 {{
    assert C ∈ 1 ‥ 1024
    mut i32 idx ← 0
    if flag {{
        idx ← unk
    }}
    return xs[[idx]]
}}"
        );
        let join_hits = fact_loss_hits(
            &if_join,
            DiagnosticId::KernelFlowFactLost,
            WarningKind::KernelFlowFactLost,
        );
        assert_eq!(
            join_hits,
            vec![(DiagnosticId::KernelFlowFactLost, Some("idx".to_string()))],
            "expected W0075 for index-used if-join on tier `{tier}`"
        );
    }
}

#[test]
fn degrading_loop_bound_or_divisor_warns_inside_kernel() {
    let source = r"@ kernel
@ public
fn degrade_bound_and_div<size C>(tensor<f32, [C]> xs, i32 unk, bool flag) → i32 {
    assert C ∈ 1 ‥ 1024
    mut i32 bound ← 4
    if flag {
        bound ← unk
    }
    mut i32 total ← 0
    for range 0 ‥ bound let k {
        total ← total + k
    }
    mut i32 denom ← 2
    denom ← unk
    let i32 q ← 100 / denom
    return total + q
}";
    let hits = fact_loss_hits(
        source,
        DiagnosticId::KernelFlowFactLost,
        WarningKind::KernelFlowFactLost,
    );
    assert_eq!(
        hits,
        vec![
            (DiagnosticId::KernelFlowFactLost, Some("bound".to_string())),
            (DiagnosticId::KernelFlowFactLost, Some("denom".to_string())),
        ]
    );
}

#[test]
fn degrading_when_merge_warns_when_axis_or_index_bound_lost() {
    let source = r"@ kernel
@ public
fn degrade_when<size C>(tensor<f32, [C]> xs, mut tensor<f32, [C]> out, i32 unk, bool flag) → void {
    assert C ∈ 1 ‥ 1024
    for from xs at [j] thread lane let v {
        let i32 idx ← when flag then j else unk
        out[[j]] ← xs[[idx]] + v
    }
}";
    let hits = fact_loss_hits(
        source,
        DiagnosticId::KernelFlowFactLost,
        WarningKind::KernelFlowFactLost,
    );
    assert_eq!(
        hits,
        vec![(DiagnosticId::KernelFlowFactLost, Some("idx".to_string()))]
    );
}

#[test]
fn clamps_plain_counters_and_float_accumulators_stay_silent() {
    let source = r"@ kernel
@ public
fn silent_idioms<size C>(tensor<f32, [C]> xs, i32 active_cols, i32 n0, bool flag) → f32 {
    assert C ∈ 1 ‥ 1024
    let i32 c_len ← C
    mut i32 n ← active_cols
    if n ≻ c_len { n ← c_len }
    if n ≺ 0 { n ← 0 }
    let i32 n_hi ← when n0 ≻ c_len then c_len else n0
    let i32 n_clamped ← when n_hi ≺ 0 then 0 else n_hi
    mut i32 count ← 0
    mut f32 acc ← 0.0
    for range 0 ‥ n let i {
        count ← count + 1
        acc ← acc + xs[[i]]
    }
    if flag {
        count ← count + 2
        acc ← acc + 1.0
    }
    if n_clamped ≻ 0 {
        acc ← acc + xs[[n_clamped - 1]]
    }
    return acc
}";
    let conv_hits = fact_loss_hits(
        source,
        DiagnosticId::KernelConversionFactLost,
        WarningKind::KernelConversionFactLost,
    );
    let flow_hits = fact_loss_hits(
        source,
        DiagnosticId::KernelFlowFactLost,
        WarningKind::KernelFlowFactLost,
    );
    assert!(conv_hits.is_empty(), "unexpected W0074: {conv_hits:?}");
    assert!(flow_hits.is_empty(), "unexpected W0075: {flow_hits:?}");
}

#[test]
fn host_code_outside_kernel_and_thread_lane_is_silent() {
    let source = r"@ public
fn host_fn<size C>(tensor<f32, [C]> xs, i32 unk, bool flag) → i32 {
    assert C ∈ 1 ‥ 1024
    let i32 c_len ← C ↦ i32 ⊥ 0
    mut i32 idx ← C - 1
    if flag {
        idx ← unk
    }
    let i32 picked ← when flag then idx else unk
    return c_len + picked
}";
    let conv_hits = fact_loss_hits(
        source,
        DiagnosticId::KernelConversionFactLost,
        WarningKind::KernelConversionFactLost,
    );
    let flow_hits = fact_loss_hits(
        source,
        DiagnosticId::KernelFlowFactLost,
        WarningKind::KernelFlowFactLost,
    );
    assert!(conv_hits.is_empty(), "host code must not emit W0074");
    assert!(flow_hits.is_empty(), "host code must not emit W0075");
}
