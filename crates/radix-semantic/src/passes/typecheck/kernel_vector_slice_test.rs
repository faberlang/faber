//! Semantic admission and refusal tests for kernel-only direct rank-1
//! `slice<size N>(off)` ↔ `vector<T, [N]>` bridges (`N ∈ {2, 3, 4}`).

use crate::view_qualification::ViewRequirements;
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn analyze(target: Target, source: &str) -> crate::test_support::AnalyzedFixture {
    let mut cfg = crate::PassConfig::for_target(target);
    cfg.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    crate::test_support::analyze_source_with_config(source, cfg)
}

fn error_ids(result: &crate::test_support::AnalyzedFixture) -> Vec<DiagnosticId> {
    result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .filter_map(|d| d.diagnostic_id)
        .collect()
}

fn views_refused_on(source: &str, target: Target) -> Vec<(DiagnosticId, radix_lexer::Span)> {
    let neutral = analyze(Target::HirFhir, source);
    let hir = neutral.hir.as_ref().expect("analyzed HIR");
    ViewRequirements::collect(hir, &neutral.types, &neutral.interner).refusals(target)
}

#[test]
fn kernel_vector_slice_bridge_admission_and_refusals() {
    // 1. Direct `↤` load and `⇇` store for N ∈ {2, 3, 4} are admitted identically
    //    on both Target::MirClif and CPU target Target::HirRust.
    for width in [2_u8, 3, 4] {
        let lanes = (0..width)
            .map(|i| format!("v[{i}] * 2.0"))
            .collect::<Vec<_>>()
            .join(", ");
        let source = format!(
            "@ kernel\n@ public\nfn scale(mut tf32[16] out, tf32[16] row, i32 off) → void {{\n    let vector<f32, [{width}]> v ↤ row.slice<size {width}>(off)\n    let vector<f32, [{width}]> w ← [{lanes}] ↦ vector<f32, [{width}]>\n    out.slice<size {width}>(off) ⇇ w\n}}\n"
        );
        for target in [Target::MirClif, Target::HirRust] {
            let result = analyze(target, &source);
            let errors = error_ids(&result);
            assert!(
                errors.is_empty(),
                "width {width} on {target:?} should be admitted, got {errors:?}: {:?}",
                result.diagnostics
            );
            assert!(
                views_refused_on(&source, target).is_empty(),
                "width {width} on {target:?} should have no deferred view refusals"
            );
        }
    }

    // 2. Non-admissible views keep E1847 (`TensorSliceViewTargetUnsupported`) on CPU target.
    let e1847_cases = [
        // Standalone kernel slice binding (not direct ↤ vector / ⇇ vector)
        (
            "standalone",
            "@ kernel\n@ public\nfn f(tf32[16] row, i32 off) → void {\n    let tf32[4] s ← row.slice<size 4>(off)\n}\n",
        ),
        // Escaping return slice view
        (
            "escaping",
            "@ kernel\n@ public\nfn f(tf32[16] row, i32 off) → tf32[4] {\n    return row.slice<size 4>(off)\n}\n",
        ),
        // Projected receiver (`mat[0].slice<size 4>(off)`)
        (
            "projected",
            "@ kernel\n@ public\nfn f(tf32[4, 16] mat, i32 off) → void {\n    let vector<f32, [4]> v ↤ mat[0].slice<size 4>(off)\n}\n",
        ),
        // Re-sliced receiver (`row.slice<size 8>(0).slice<size 4>(off)`)
        (
            "re-sliced",
            "@ kernel\n@ public\nfn f(tf32[16] row, i32 off) → void {\n    let vector<f32, [4]> v ↤ row.slice<size 8>(0).slice<size 4>(off)\n}\n",
        ),
        // Non-kernel function
        (
            "host-fn",
            "fn f(tf32[16] row, i32 off) → void {\n    let vector<f32, [4]> v ↤ row.slice<size 4>(off)\n}\nmain {}\n",
        ),
        // Width outside {2, 3, 4}
        (
            "width-5",
            "@ kernel\n@ public\nfn f(tf32[16] row, i32 off) → void {\n    let vector<f32, [5]> v ↤ row.slice<size 5>(off)\n}\n",
        ),
        (
            "width-1",
            "@ kernel\n@ public\nfn f(tf32[16] row, i32 off) → void {\n    let vector<f32, [1]> v ↤ row.slice<size 1>(off)\n}\n",
        ),
        // Explicit `↦` instead of `↤`
        (
            "explicit-map",
            "@ kernel\n@ public\nfn f(tf32[16] row, i32 off) → void {\n    let vector<f32, [4]> v ← row.slice<size 4>(off) ↦ vector<f32, [4]>\n}\n",
        ),
    ];
    for (label, source) in e1847_cases {
        let result = analyze(Target::HirRust, source);
        let errors = error_ids(&result);
        assert!(
            errors.contains(&DiagnosticId::TensorSliceViewTargetUnsupported),
            "{label}: expected E1847, got {errors:?}: {:?}",
            result.diagnostics
        );
    }

    // 3. Extent/element mismatches on otherwise-admissible kernel bridges report E1425/E1424,
    //    never E1847.
    let mismatch_cases = [
        (
            "load-shape-mismatch",
            "@ kernel\n@ public\nfn f(tf32[16] row, i32 off) → void {\n    let vector<f32, [2]> v ↤ row.slice<size 4>(off)\n}\n",
            DiagnosticId::TensorShapeMismatch,
        ),
        (
            "load-elem-mismatch",
            "@ kernel\n@ public\nfn f(tf32[16] row, i32 off) → void {\n    let vector<f64, [4]> v ↤ row.slice<size 4>(off)\n}\n",
            DiagnosticId::TensorElementMismatch,
        ),
        (
            "store-shape-mismatch",
            "@ kernel\n@ public\nfn f(mut tf32[16] out, i32 off, vector<f32, [2]> w) → void {\n    out.slice<size 4>(off) ⇇ w\n}\n",
            DiagnosticId::TensorShapeMismatch,
        ),
        (
            "store-elem-mismatch",
            "@ kernel\n@ public\nfn f(mut tf32[16] out, i32 off, vector<f64, [4]> w) → void {\n    out.slice<size 4>(off) ⇇ w\n}\n",
            DiagnosticId::TensorElementMismatch,
        ),
    ];
    for (label, source, expected) in mismatch_cases {
        for target in [Target::MirClif, Target::HirRust] {
            let result = analyze(target, source);
            let errors = error_ids(&result);
            assert!(
                errors.contains(&expected),
                "{label} on {target:?}: expected {expected:?}, got {errors:?}: {:?}",
                result.diagnostics
            );
            assert!(
                !errors.contains(&DiagnosticId::TensorSliceViewTargetUnsupported),
                "{label} on {target:?}: must not emit E1847, got {errors:?}"
            );
            assert!(
                views_refused_on(source, target).is_empty(),
                "{label} on {target:?}: view qualification must not emit E1847"
            );
        }
    }
}
