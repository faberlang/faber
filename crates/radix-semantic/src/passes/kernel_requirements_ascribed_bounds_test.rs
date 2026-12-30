use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::analyze_source_with_config;
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn analyze_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn has_wide_intermediate_error(fixture: &crate::test_support::AnalyzedFixture) -> bool {
    fixture
        .diagnostics
        .iter()
        .any(|d| d.diagnostic_id == Some(DiagnosticId::KernelWideIntermediate))
}

#[test]
fn ascribed_literal_bounds_retain_exact_range_for_membership_and_comparison() {
    let cases = [
        (
            "membership",
            r#"
@ public
kernel add_scores(tensor<i64, [4]> src, mut tensor<i64, [4]> dst) → void {
    for from dst at [i] thread lane {
        let i64 x ← src[[i]]
        assert x ∈ (0 ∷ i64) … (2251799813685248 ∷ i64)
        dst[[i]] ← x + x
    }
}
main {}
"#,
        ),
        (
            "comparison",
            r#"
@ public
kernel add_scores(tensor<i64, [4]> src, mut tensor<i64, [4]> dst) → void {
    for from dst at [i] thread lane {
        let i64 x ← src[[i]]
        assert x ≽ (0 ∷ i64) and x ≼ (2251799813685248 ∷ i64)
        dst[[i]] ← x + x
    }
}
main {}
"#,
        ),
    ];

    for (label, source) in cases {
        let fixture = analyze_en(source);
        let errors: Vec<_> = fixture
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .collect();
        assert!(errors.is_empty(), "{label}: unexpected errors {errors:?}");
        assert!(
            !has_wide_intermediate_error(&fixture),
            "{label}: unexpected KernelWideIntermediate: {:?}",
            fixture.diagnostics
        );
    }
}

#[test]
fn ascribed_literal_bounds_reject_unguarded_overflow_and_post_branch_doubling() {
    let cases = [
        (
            "unguarded",
            r#"
@ public
kernel bad_unguarded(tensor<i64, [4]> src, mut tensor<i64, [4]> dst) → void {
    for from dst at [i] thread lane {
        let i64 x ← src[[i]]
        dst[[i]] ← x + x
    }
}
main {}
"#,
        ),
        (
            "overflow_bound_exceeds_i64_half",
            r#"
@ public
kernel bad_bound(tensor<i64, [4]> src, mut tensor<i64, [4]> dst) → void {
    for from dst at [i] thread lane {
        let i64 x ← src[[i]]
        assert x ∈ (-5000000000000000000 ∷ i64) … (5000000000000000000 ∷ i64)
        dst[[i]] ← x + x
    }
}
main {}
"#,
        ),
        (
            "after_leaving_guarded_branch",
            r#"
@ public
kernel bad_after_branch(tensor<i64, [4]> src, mut tensor<i64, [4]> dst) → void {
    for from dst at [i] thread lane {
        let i64 x ← src[[i]]
        if x ≽ (0 ∷ i64) and x ≼ (2251799813685248 ∷ i64) {
            dst[[i]] ← x + x
        }
        dst[[i]] ← x + x
    }
}
main {}
"#,
        ),
    ];

    for (label, source) in cases {
        let fixture = analyze_en(source);
        assert!(
            has_wide_intermediate_error(&fixture),
            "{label}: expected KernelWideIntermediate (E0696), got {:?}",
            fixture.diagnostics
        );
    }
}
