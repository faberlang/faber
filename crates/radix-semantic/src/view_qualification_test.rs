//! Companion tests for per-module slice-view qualification derived from analyzed HIR.

use super::*;
use crate::test_support::analyze_source_with_config;

fn analyze(target: Target, source: &str) -> crate::test_support::AnalyzedFixture {
    let mut cfg = crate::PassConfig::for_target(target);
    cfg.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, cfg)
}

fn error_ids(result: &crate::test_support::AnalyzedFixture) -> Vec<(DiagnosticId, Span)> {
    result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .filter_map(|d| d.diagnostic_id.map(|id| (id, d.span)))
        .collect()
}

fn collect_views(result: &crate::test_support::AnalyzedFixture) -> ViewRequirements {
    let hir = result.hir.as_ref().expect("analyzed HIR");
    ViewRequirements::collect(hir, &result.types, &result.interner)
}

fn corpus_body(fixture: &str) -> String {
    let body = fixture
        .split_once("+++ faber\n")
        .expect("faber section")
        .1
        .split("\n+++ ")
        .next()
        .expect("body before next section");
    body.replace("import from \"norma:console\"", "")
        .replace("console.out ⇇", "print")
}

#[test]
fn qualification_is_per_target_and_matches_eager_spans() {
    for (fixture, expected) in [
        (
            include_str!(
                "../../../corpus/behavior/byte-slice-view/byte-view-endian-tensor-roundtrip/main.fab"
            ),
            DiagnosticId::SliceViewTargetUnsupported,
        ),
        (
            include_str!(
                "../../../corpus/behavior/tensor/tensor-window-copy-into-writes-the-base/main.fab"
            ),
            DiagnosticId::TensorSliceViewTargetUnsupported,
        ),
    ] {
        let body = corpus_body(fixture);
        let neutral = analyze(Target::HirFhir, &body);
        assert!(
            error_ids(&neutral).is_empty(),
            "neutral FHIR should preserve well-formed views: {:?}",
            neutral.diagnostics
        );
        let views = collect_views(&neutral);
        assert!(!views.is_empty());

        let bytes = views.snapshot().expect("snapshot views");
        let restored = ViewRequirements::restore(&bytes).expect("restore views");
        assert_eq!(views, restored);
        assert_eq!(
            views.refusals(Target::HirC),
            restored.refusals(Target::HirC)
        );
        let mut extra = bytes;
        extra.push(0);
        assert!(ViewRequirements::restore(&extra).is_err());

        for target in [
            Target::HirC,
            Target::HirGo,
            Target::MirWasm,
            Target::MirStepper,
        ] {
            let refusals = views.refusals(target);
            assert!(!refusals.is_empty(), "{target:?}");
            assert!(refusals.iter().all(|(id, _)| *id == expected));
            let eager = error_ids(&analyze(target, &body));
            for refusal in &refusals {
                assert!(
                    eager.contains(refusal),
                    "{target:?} deferred refusal {refusal:?} missing from eager diagnostics {eager:?}"
                );
            }
        }
        assert!(views.refusals(Target::MirClif).is_empty());
        assert!(error_ids(&analyze(Target::MirClif, &body)).is_empty());
    }
}

#[test]
fn explicit_and_forwarded_byte_sizes_are_collected_with_exact_spans() {
    let explicit = "main {\n    let list<b8> raw ← |00 01 02 03|\n    let ref list<b8, size 2> view ← raw.slice<size 2>(1)\n    print view[0]\n}\n";
    let forwarded = "fn first<size N>(list<b8, [N]> raw, signed off) → u8 ⇥ string {\n    let ref list<b8, [N]> view ← raw.slice<size N>(off)\n    return view[0] ↦ u8\n}\nmain {\n    let list<b8, [2]> raw ← |2a 30| ↦ list<b8, [2]>\n    print first<size 2>(raw, 0) ⊥ 0\n}\n";
    for source in [explicit, forwarded] {
        let neutral = analyze(Target::HirFhir, source);
        assert!(error_ids(&neutral).is_empty(), "{:?}", neutral.diagnostics);
        let views = collect_views(&neutral);
        assert_eq!(views.len(), 1, "{views:?}");
        assert!(views.refusals(Target::HirRust).is_empty());
        assert!(views.refusals(Target::MirClif).is_empty());
        for target in [Target::HirC, Target::HirGo] {
            let refusals = views.refusals(target);
            let eager = error_ids(&analyze(target, source));
            assert!(
                eager.contains(&refusals[0]),
                "{target:?}: deferred {:?} missing from eager {eager:?}",
                refusals[0]
            );
        }
    }
}

#[test]
fn tensor_views_preserve_symbolic_tails_and_refuse_rust_c_go() {
    let source = "fn window<size D>(tf32[4, D] raw) → void {\n    let tf32[2, D] result ← raw.slice<size 2>(1)\n}\nmain {}\n";
    let neutral = analyze(Target::HirFhir, source);
    assert!(error_ids(&neutral).is_empty(), "{:?}", neutral.diagnostics);
    let views = collect_views(&neutral);
    assert_eq!(views.len(), 1);
    assert!(views.refusals(Target::MirClif).is_empty());
    for target in [Target::HirRust, Target::HirC, Target::HirGo] {
        let refusals = views.refusals(target);
        let eager = error_ids(&analyze(target, source));
        assert!(
            eager.contains(&refusals[0]),
            "{target:?}: deferred {:?} missing from eager {eager:?}",
            refusals[0]
        );
        assert_eq!(
            refusals[0].0,
            DiagnosticId::TensorSliceViewTargetUnsupported
        );
    }
}

#[test]
fn invalid_receiver_size_shape_and_lifetime_diagnostics_stay_eager_on_fhir() {
    for (source, expected) in [
        (
            "main {\n let list<b8> raw ← |00 01 02 03|\n let size n ← 2\n print raw.slice<size n>(1).length()\n}\n",
            DiagnosticId::SliceViewSizeNotStatic,
        ),
        (
            "main {\n let list<signed> raw ← [1, 2, 3]\n print raw.slice<size 2>(1).length()\n}\n",
            DiagnosticId::SliceViewRequiresByteList,
        ),
        (
            "fn window<size Shape>(tensor<f32, Shape> raw) → void {\n print raw.slice<size 2>(1)\n}\nmain {}\n",
            DiagnosticId::TensorSliceViewRequiresStaticShape,
        ),
        (
            "main {\n mut list<b8> raw ← |00 01 02 03|\n let ref list<b8, size 2> view ← raw.slice<size 2>(1)\n raw[0] ← 9\n print view[0]\n}\n",
            DiagnosticId::WriteWhileBorrowed,
        ),
        (
            "fn swallow(own list<b8> raw) → void { print raw[0] }\nmain {\n let list<b8> raw ← |00 01 02 03|\n let ref list<b8, size 2> view ← raw.slice<size 2>(1)\n swallow(own raw)\n print view[0]\n}\n",
            DiagnosticId::CannotMoveWhileBorrowed,
        ),
    ] {
        let neutral = analyze(Target::HirFhir, source);
        let found = error_ids(&neutral);
        assert!(
            found.iter().any(|(id, _)| *id == expected),
            "expected {expected:?}, got {found:?} for:\n{source}"
        );
        assert!(
            !found.iter().any(|(id, _)| matches!(
                id,
                DiagnosticId::SliceViewTargetUnsupported
                    | DiagnosticId::TensorSliceViewTargetUnsupported
            )),
            "unexpected target refusal in {found:?}"
        );
        if expected != DiagnosticId::WriteWhileBorrowed
            && expected != DiagnosticId::CannotMoveWhileBorrowed
        {
            assert!(
                collect_views(&neutral).is_empty(),
                "invalid view must not be collected for:\n{source}"
            );
        }
    }
}

#[test]
fn two_argument_copy_slice_has_no_view_requirements() {
    let source = "main {\n    let list<b8> raw ← |00 01 02 03|\n    let list<b8> window ← raw.slice(1, 3) ⊥ |00|\n    print window[0]\n}\n";
    let neutral = analyze(Target::HirFhir, source);
    assert!(error_ids(&neutral).is_empty(), "{:?}", neutral.diagnostics);
    assert!(collect_views(&neutral).is_empty());
}

#[test]
fn restore_rejects_reversed_spans() {
    let bytes = postcard::to_allocvec(&vec![(View::Bytes, Span { start: 10, end: 4 })])
        .expect("serialize reversed span");
    assert!(ViewRequirements::restore(&bytes).is_err());
}
