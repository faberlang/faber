//! Semantic regression tests for `W0074` (`StaticFactLostConversion`) and
//! `W0075` (`StaticFactDegradedLocal`) under `#2806`.

use radix_diagnostics::{DiagnosticGroups, DiagnosticId};
use radix_target::Target;

use crate::locale::LocalePack;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use crate::{SemanticErrorKind, WarningKind};

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("installed en pack should load")
}

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    analyze_source_with_config(source, config)
}

fn fact_warnings(fixture: &AnalyzedFixture, id: DiagnosticId) -> Vec<&crate::SemanticError> {
    fixture
        .diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(id))
        .collect()
}

#[test]
fn static_fact_warnings_are_registered_in_perf_group_and_en_la_packs() {
    assert_eq!(DiagnosticId::StaticFactLostConversion.code(), "W0074");
    assert_eq!(DiagnosticId::StaticFactDegradedLocal.code(), "W0075");
    assert!(
        DiagnosticId::StaticFactLostConversion
            .groups()
            .contains(DiagnosticGroups::PERF)
    );
    assert!(
        DiagnosticId::StaticFactDegradedLocal
            .groups()
            .contains(DiagnosticGroups::PERF)
    );

    for locale in ["en", "la"] {
        let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
            .expect("pack should load");
        for id in [
            DiagnosticId::StaticFactLostConversion,
            DiagnosticId::StaticFactDegradedLocal,
        ] {
            let diag = radix_diagnostics::Diagnostic::warning("").with_code(id.code());
            let row = pack
                .render_diagnostic_text(&diag)
                .unwrap_or_else(|err| panic!("{locale} render failed for {}: {err:?}", id.code()))
                .unwrap_or_else(|| panic!("{locale} missing {}", id.code()));
            assert!(!row.message.is_empty(), "{locale} empty message for {id:?}");
            let help = row
                .help
                .as_deref()
                .unwrap_or_else(|| panic!("{locale} missing help for {id:?}"));
            assert!(!help.is_empty(), "{locale} empty help for {id:?}");
            assert!(
                !row.message.contains('{') && !help.contains('{'),
                "{locale} unresolved placeholder for {id:?}: {row:?}"
            );
        }
    }
}

#[test]
fn trigger1_fallback_and_lossy_conversions_warn_across_all_kernel_tiers() {
    for tier in ["", " relaxed", " unsafe"] {
        let source = format!(
            r"
@ kernel{tier}
@ public
fn drop_axis<size R, size C>(
    tensor<f32, [R, C]> src,
    mut tensor<f32, [R, C]> dst
) → void {{
    let i32 c_len ← C ↦ i32 ⊥ 0
    if R ≽ 1 {{
        for range 0 ‥ c_len let j {{
            dst[[0, j]] ← src[[0, j]]
        }}
    }}
}}
"
        );
        let fixture = analyze_en(&source);
        assert!(
            fixture.is_ok(),
            "tier={tier:?} diagnostics: {:?}",
            fixture.diagnostics
        );
        let w74 = fact_warnings(&fixture, DiagnosticId::StaticFactLostConversion);
        assert_eq!(
            w74.len(),
            1,
            "tier={tier:?} expected 1 W0074 warning, got: {:?}",
            fixture.diagnostics
        );
        assert_eq!(
            w74[0].kind,
            SemanticErrorKind::Warning(WarningKind::StaticFactLostConversion)
        );
    }

    let policy_source = r"
@ kernel
@ public
fn lossy_axis<size C>(
    tensor<i32, [C]> src,
    mut tensor<i32, [C]> dst
) → void {
    let wrapping<i32> w ← C ↦ wrapping<i32>
    let saturating<i32> s ← C ↦ saturating<i32>
    if C ≽ 1 {
        dst[[0]] ← src[[0]] + (w ↦ i32) + (s ↦ i32)
    }
}
";
    let fixture = analyze_en(policy_source);
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    assert_eq!(
        fact_warnings(&fixture, DiagnosticId::StaticFactLostConversion).len(),
        2,
        "expected W0074 on wrapping and saturating conversions of size param C, got: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn trigger1_assert_bound_and_direct_bind_does_not_warn() {
    let source = r"
@ kernel
@ public
fn clean_axis<size R, size C>(
    tensor<f32, [R, C]> src,
    mut tensor<f32, [R, C]> dst
) → void {
    assert C ∈ 1 … 16777215
    let i32 c_len ← C
    if R ≽ 1 {
        for range 0 ‥ c_len let j {
            dst[[0, j]] ← src[[0, j]]
        }
    }
}
";
    let fixture = analyze_en(source);
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    assert!(
        fact_warnings(&fixture, DiagnosticId::StaticFactLostConversion).is_empty(),
        "clean assert + direct bind must not emit W0074: {:?}",
        fixture.diagnostics
    );
    assert!(
        fact_warnings(&fixture, DiagnosticId::StaticFactDegradedLocal).is_empty(),
        "clean assert + direct bind must not emit W0075: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn trigger2_mut_store_if_join_and_when_merge_warn_when_degrading_facts() {
    let mut_store = r"
@ kernel
@ public
fn degrade_mut<size R, size C>(
    tensor<f32, [R, C]> src,
    mut tensor<f32, [R, C]> dst,
    i32 other
) → void {
    mut i32 n ← C
    n ← other
    if R ≽ 1 {
        for range 0 ‥ n let j {
            dst[[0, j]] ← src[[0, j]]
        }
    }
}
";
    let fixture = analyze_en(mut_store);
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    assert!(
        !fact_warnings(&fixture, DiagnosticId::StaticFactDegradedLocal).is_empty(),
        "mut store dropping axis bound must emit W0075: {:?}",
        fixture.diagnostics
    );

    let if_join = r"
@ kernel unsafe
@ public
fn degrade_if_join<size R, size C>(
    tensor<f32, [R, C]> src,
    mut tensor<f32, [R, C]> dst,
    bool flag,
    i32 other
) → void {
    mut i32 n ← C
    if flag {
        n ← other
    }
    if R ≽ 1 {
        for range 0 ‥ n let j {
            dst[[0, j]] ← src[[0, j]]
        }
    }
}
";
    let fixture = analyze_en(if_join);
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    assert!(
        !fact_warnings(&fixture, DiagnosticId::StaticFactDegradedLocal).is_empty(),
        "if-join dropping axis bound (even in unsafe kernel) must emit W0075: {:?}",
        fixture.diagnostics
    );

    let when_merge = r"
@ kernel
@ public
fn degrade_when<size R, size C>(
    tensor<f32, [R, C]> src,
    mut tensor<f32, [R, C]> dst,
    bool flag,
    i32 other
) → void {
    let i32 c_len ← C
    let i32 n ← when flag then c_len else other
    if R ≽ 1 {
        for range 0 ‥ n let j {
            dst[[0, j]] ← src[[0, j]]
        }
    }
}
";
    let fixture = analyze_en(when_merge);
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    assert!(
        !fact_warnings(&fixture, DiagnosticId::StaticFactDegradedLocal).is_empty(),
        "when merge dropping axis bound must emit W0075: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn trigger2_counters_float_accumulators_and_clamps_do_not_warn() {
    let source = r"
@ kernel
@ public
fn clean_accum_and_clamp<size R, size C>(
    tensor<f32, [R, C]> src,
    mut tensor<f32, [R, C]> dst,
    i32 active_cols
) → void {
    let i32 c_len ← C
    mut i32 n ← active_cols
    if n ≻ c_len { n ← c_len }
    if n ≺ 0 { n ← 0 }
    let i32 n_hi ← when active_cols ≻ c_len then c_len else active_cols
    let i32 n_clamped ← when n_hi ≺ 0 then 0 else n_hi
    mut i32 count ← 0
    mut f32 acc ← 0.0
    if R ≽ 1 {
        for range 0 ‥ n let j {
            count ← count + 1
            acc ← acc + src[[0, j]]
            dst[[0, j]] ← acc
        }
        for range 0 ‥ n_clamped let j {
            dst[[0, j]] ← dst[[0, j]] + (count ↦ f32)
        }
    }
}
";
    let fixture = analyze_en(source);
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    assert!(
        fact_warnings(&fixture, DiagnosticId::StaticFactLostConversion).is_empty(),
        "clean accumulators/clamps must not emit W0074: {:?}",
        fixture.diagnostics
    );
    assert!(
        fact_warnings(&fixture, DiagnosticId::StaticFactDegradedLocal).is_empty(),
        "clean accumulators/clamps must not emit W0075: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn trigger1_and_trigger2_are_silent_in_ordinary_host_code() {
    let host = r"
fn host<size C>(i32 other, bool flag) → i32 {
    let i32 c_len ← C ↦ i32 ⊥ 0
    mut i32 n ← C
    n ← other
    let i32 m ← when flag then c_len else other
    return n + m
}
";
    let fixture = analyze_en(host);
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    assert!(
        fact_warnings(&fixture, DiagnosticId::StaticFactLostConversion).is_empty(),
        "host code must not emit W0074: {:?}",
        fixture.diagnostics
    );
    assert!(
        fact_warnings(&fixture, DiagnosticId::StaticFactDegradedLocal).is_empty(),
        "host code must not emit W0075: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn trigger1_and_trigger2_fire_inside_host_thread_lane_body() {
    let source = r"
fn lane_host<size N>(tensor<i32, [N]> src, mut tensor<i32, [N]> dst, i32 other) → void {
    for from src at [i] thread lane let v {
        let i32 n_len ← N ↦ i32 ⊥ 0
        mut i32 idx ← N
        idx ← other
        dst[[i]] ← v + n_len + idx
    }
}
";
    let fixture = analyze_en(source);
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    assert_eq!(
        fact_warnings(&fixture, DiagnosticId::StaticFactLostConversion).len(),
        1,
        "thread lane must emit W0074: {:?}",
        fixture.diagnostics
    );
    assert_eq!(
        fact_warnings(&fixture, DiagnosticId::StaticFactDegradedLocal).len(),
        1,
        "thread lane must emit W0075: {:?}",
        fixture.diagnostics
    );
}
