#![cfg(feature = "private-tests")]
//! `list<b8>.slice<size N>(off)` typing and borrow identities.
//!
//! The sized byte view is checked against the byte-list receiver, requires a
//! compile-time size, and reports SEM052/SEM053 through the same view roots as
//! a tensor view. The two-argument copy-out window keeps its own contract.

use crate::test_support::analyze_source_with_config;
use radix_diagnostics::DiagnosticId;

fn analyzed(source: &str) -> Vec<(&'static str, Option<DiagnosticId>)> {
    analyzed_on(radix_target::Target::HirRust, source)
}

fn analyzed_on(
    target: radix_target::Target,
    source: &str,
) -> Vec<(&'static str, Option<DiagnosticId>)> {
    let mut config = crate::PassConfig::for_target(target);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = analyze_source_with_config(source, config);
    result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| {
            (
                crate::catalog_semantic::semantic_spec(d.kind).code,
                d.diagnostic_id,
            )
        })
        .collect()
}

const VIEW: &str = "main {\n    let list<b8> raw ← |00 01 02 03|\n    let ref list<b8, size 2> view ← raw.slice<size 2>(1)\n    print view[0]\n}\n";

#[test]
fn byte_slice_view_types_as_a_read_only_sized_view() {
    assert!(analyzed(VIEW).is_empty());
}

#[test]
fn the_two_argument_window_keeps_its_copy_contract() {
    let source = "main {\n    let list<b8> raw ← |00 01 02 03|\n    let list<b8> window ← raw.slice(1, 3) ⊥ |00|\n    print window[0]\n}\n";
    assert!(analyzed(source).is_empty());
}

#[test]
fn a_non_byte_receiver_is_refused() {
    let source = "main {\n    let list<signed> raw ← [1, 2, 3]\n    let ref list<signed, size 2> view ← raw.slice<size 2>(1)\n    print view[0]\n}\n";
    let found = analyzed(source);
    assert_eq!(
        found.first().copied(),
        Some(("SEM011", Some(DiagnosticId::SliceViewRequiresByteList))),
        "{found:?}"
    );
}

#[test]
fn a_runtime_size_is_refused() {
    let source = "main {\n    let list<b8> raw ← |00 01 02 03|\n    let size n ← 2\n    print raw.slice<size n>(1).length()\n}\n";
    let found = analyzed(source);
    assert_eq!(
        found.first().copied(),
        Some(("SEM011", Some(DiagnosticId::SliceViewSizeNotStatic))),
        "{found:?}"
    );
}

#[test]
fn a_missing_size_is_refused() {
    let source = "main {\n    let list<b8> raw ← |00 01 02 03|\n    print raw.slice(1)\n}\n";
    assert_eq!(
        analyzed(source),
        [("SEM011", Some(DiagnosticId::SliceViewSizeRequired))]
    );
}

#[test]
fn a_non_byte_receiver_is_refused_before_the_lowering_gate() {
    let source = "main {\n    let list<signed> raw ← [1, 2, 3]\n    print raw.slice<size 2>(1).length()\n}\n";
    let found = analyzed_on(radix_target::Target::MirClif, source);
    assert_eq!(
        found.first().copied(),
        Some(("SEM011", Some(DiagnosticId::SliceViewRequiresByteList))),
        "{found:?}"
    );
    assert!(
        !found
            .iter()
            .any(|d| *d == ("SEM011", Some(DiagnosticId::SliceViewTargetUnsupported))),
        "{found:?}"
    );
}

#[test]
fn a_runtime_size_is_refused_before_the_lowering_gate() {
    let source = "main {\n    let list<b8> raw ← |00 01 02 03|\n    let size n ← 2\n    print raw.slice<size n>(1).length()\n}\n";
    let found = analyzed_on(radix_target::Target::MirClif, source);
    assert_eq!(
        found.first().copied(),
        Some(("SEM011", Some(DiagnosticId::SliceViewSizeNotStatic))),
        "{found:?}"
    );
    assert!(
        !found
            .iter()
            .any(|d| *d == ("SEM011", Some(DiagnosticId::SliceViewTargetUnsupported))),
        "{found:?}"
    );
}

#[test]
fn a_write_to_the_source_while_the_view_is_live_is_refused() {
    let source = "main {\n    mut list<b8> raw ← |00 01 02 03|\n    let ref list<b8, size 2> view ← raw.slice<size 2>(1)\n    raw[0] ← 9\n    print view[0]\n}\n";
    assert_eq!(
        analyzed(source),
        [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))]
    );
}

#[test]
fn a_move_of_the_source_while_the_view_is_live_is_refused() {
    let source = "fn swallow(own list<b8> raw) → void { print raw[0] }\nmain {\n    let list<b8> raw ← |00 01 02 03|\n    let ref list<b8, size 2> view ← raw.slice<size 2>(1)\n    swallow(own raw)\n    print view[0]\n}\n";
    assert_eq!(
        analyzed(source),
        [("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed))]
    );
}

#[test]
fn a_byte_view_decodes_as_an_endian_scalar_and_tensor_source() {
    for source in [
        "main {\n    let list<b8> raw ← |00 00 00 2a|\n    let u32 value ← raw.slice<size 4>(0) ↦ u32 via le\n    print value\n}\n",
        "main {\n    let list<b8> raw ← |00 00 00 2a|\n    let tensor<u32, [1]> value ← raw.slice<size 4>(0) ↦ tensor<u32, [1]> via le\n    print value[0]\n}\n",
    ] {
        assert!(analyzed(source).is_empty(), "{source}");
    }
}

#[test]
fn byte_slice_view_is_admitted_on_clif_and_refused_on_wasm_and_interpreter() {
    let config = |target| {
        let mut config = crate::PassConfig::for_target(target);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("load English locale pack"),
        );
        config
    };
    for fixture in [
        include_str!(
            "../../../../../corpus/behavior/byte-slice-view/byte-slice-view-valid-offset/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/byte-slice-view/byte-slice-view-fails-alternate-exit/main.fab"
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let source = source.split("\n+++ ").next().unwrap();
        let result = analyze_source_with_config(source, config(radix_target::Target::MirClif));
        assert!(
            !result.diagnostics.iter().any(|d| d.is_error()),
            "{source}: {:?}",
            result.diagnostics
        );
        for target in [
            radix_target::Target::MirWasm,
            radix_target::Target::MirStepper,
        ] {
            let found = analyzed_on(target, source);
            assert!(
                found.contains(&("SEM011", Some(DiagnosticId::SliceViewTargetUnsupported))),
                "{target:?}: {found:?}"
            );
        }
    }
    for target in [
        radix_target::Target::MirWasm,
        radix_target::Target::MirStepper,
    ] {
        let result = analyze_source_with_config(VIEW, config(target));
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::SliceViewTargetUnsupported)),
            "{target:?}: {:?}",
            result.diagnostics
        );
    }
    let copy = "main {\n    let list<b8> raw ← |00 01 02 03|\n    let list<b8> window ← raw.slice(1, 3) ⊥ |00|\n    print window[0]\n}\n";
    let result = analyze_source_with_config(copy, config(radix_target::Target::MirClif));
    assert!(
        !result.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn tensor_window_slice_preserves_the_symbolic_tail_on_clif() {
    let source = "fn window<size D>(tf32[4, D] raw) → void {\n    let tf32[2, D] result ← raw.slice<size 2>(1)\n}\nmain {}\n";
    let found = analyzed_on(radix_target::Target::MirClif, source);
    assert!(found.is_empty(), "{found:?}");
    let found = analyzed_on(radix_target::Target::HirRust, source);
    assert!(
        found.contains(&(
            "SEM011",
            Some(DiagnosticId::TensorSliceViewTargetUnsupported)
        )),
        "{found:?}"
    );
}

#[test]
fn tensor_window_witness_errors_precede_the_target_gate() {
    for (params, witness, expected) in [
        (
            "let size n ← 2",
            "<size n>",
            DiagnosticId::SliceViewSizeNotStatic,
        ),
        ("", "", DiagnosticId::SliceViewSizeRequired),
        ("", "<f32>", DiagnosticId::GenericTypeArgSort),
    ] {
        let source = format!(
            "fn window(tf32[4, 2] raw) → void {{\n    {params}\n    print raw.slice{witness}(1)\n}}\nmain {{}}\n"
        );
        for target in [radix_target::Target::MirClif, radix_target::Target::HirRust] {
            let found = analyzed_on(target, &source);
            assert!(
                found.contains(&("SEM011", Some(expected))),
                "{target:?}: {found:?}"
            );
            assert!(
                !found.iter().any(|d| matches!(
                    d.1,
                    Some(
                        DiagnosticId::TensorSliceViewTargetUnsupported
                            | DiagnosticId::TensorSliceViewRequiresStaticShape
                    )
                )),
                "{target:?}: {found:?}"
            );
        }
    }
}

#[test]
fn tensor_window_slice_requires_a_resolved_nonempty_shape_before_the_target_gate() {
    for shape in ["Shape", "[]"] {
        let source = format!(
            "fn window<size Shape>(tensor<f32, {shape}> raw) → void {{\n    print raw.slice<size 2>(1)\n}}\nmain {{}}\n"
        );
        for target in [radix_target::Target::MirClif, radix_target::Target::HirRust] {
            let found = analyzed_on(target, &source);
            assert!(
                found.contains(&(
                    "SEM011",
                    Some(DiagnosticId::TensorSliceViewRequiresStaticShape)
                )),
                "{target:?}: {found:?}"
            );
            assert!(
                !found
                    .iter()
                    .any(|d| d.1 == Some(DiagnosticId::TensorSliceViewTargetUnsupported)),
                "{target:?}: {found:?}"
            );
        }
    }
}

#[test]
fn tensor_window_offset_must_be_integer_on_both_targets() {
    let source =
        "fn window(tf32[4, 2] raw) → void {\n    print raw.slice<size 2>(\"bad\")\n}\nmain {}\n";
    for target in [radix_target::Target::MirClif, radix_target::Target::HirRust] {
        let found = analyzed_on(target, source);
        assert!(
            found
                .iter()
                .any(|d| d.1 == Some(DiagnosticId::SemanticArgumentTypeMismatch)),
            "{target:?}: {found:?}"
        );
    }
}
