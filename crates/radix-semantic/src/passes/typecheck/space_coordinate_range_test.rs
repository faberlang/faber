//! Flow proofs for coordinates of points produced by space iteration.

use radix_diagnostics::DiagnosticId;
use radix_lexer::Span;

use crate::PassConfig;
use crate::test_support;
use radix_target::Target;

fn analyze(source: &str) -> test_support::AnalyzedFixture {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    let config = PassConfig {
        locale_pack: Some(pack),
        ..PassConfig::for_target(Target::MirClif)
    };
    test_support::analyze_source_with_config(source, config)
}
fn unproven_indexes(result: &test_support::AnalyzedFixture) -> Vec<Span> {
    result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::UnprovenKernelIndex))
        .map(|d| d.span)
        .collect()
}

#[test]
fn space_point_coordinate_ranges_prove_index_aliases_and_clamps() {
    let result = analyze(
        r#"
space Work { axis i32 group ∈ 0 ‥ 32 axis i32 e ∈ [1, 3, 7] }
kernel k(tensor<i32, [256]> src, tensor<i32, [254]> capped) → void {
    for from Work thread lane let p {
        let i32 e ← p.e
        let i32 raw ← p.group * 8 + 7
        let i32 cap ← 253
        let i32 d ← raw ⊓ cap
        let i32 a ← src[e]
        let i32 b ← capped[d]
        let i32 c ← src[p.group * 8 + 7]
    }
}
"#,
    );
    assert!(
        !result.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        result.diagnostics
    );
    assert!(
        unproven_indexes(&result).is_empty(),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn space_coordinate_values_do_not_assume_positions_or_arbitrary_point_membership() {
    let result = analyze(
        r#"
space Offset { axis i32 x ∈ [4, 6, 8] }
kernel k(tensor<i32, [3]> src, tensor<i32, [9]> fits, point<Offset> q) → void {
    for from Offset thread lane let p {
        let i32 a ← src[p.x]
        let i32 b ← fits[q.x]
    }
}

"#,
    );
    assert!(
        !result.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        result.diagnostics
    );
    assert_eq!(
        unproven_indexes(&result).len(),
        2,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn space_coordinate_ranges_cover_derived_domains_and_reduction_binders() {
    let result = analyze(
        r#"
space Base<size N> { axis i32 x ∈ 1 … 8 step 2 }
space Concrete = Base<size 8>
space Derived = Concrete { with x ≻ 1 }
kernel k(tensor<i32, [8]> src, mut tensor<i32, [1]> dst) → void {
    for from Derived thread lane let p {
        let i32 x ← p.x
        let i32 a ← src[x]
    }
    dst[0] ← reduce via sum from Derived let p { return src[p.x] }
}
"#,
    );
    assert!(
        !result.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        result.diagnostics
    );
    assert!(
        unproven_indexes(&result).is_empty(),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn space_size_coordinate_conversions_preserve_success_and_fallback_ranges() {
    let result = analyze(
        r#"
space Base<size N> { axis size x ∈ [1, 3, N] }
space Concrete = Base<size 7>
kernel k(tensor<i32, [8]> src, tensor<i32, [2]> small) → void {
    for from Concrete thread lane let p {
        let i32 x ← p.x ↦ i32 ⊥ 0
        let i32 y ← (p.x ↦ i32 ⊥ 1)
        let i32 z ← (p.x ↦ i32 ⊥ 9)
        let i32 a ← src[x]
        let i32 b ← src[y]
        let i32 c ← src[z]
        let i32 d ← small[x]
    }
}
"#,
    );
    assert!(
        !result.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        result.diagnostics
    );
    assert_eq!(
        unproven_indexes(&result).len(),
        2,
        "{:?}",
        result.diagnostics
    );
}
