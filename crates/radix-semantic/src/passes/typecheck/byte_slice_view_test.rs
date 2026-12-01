//! `list<b8>.slice<size N>(off)` typing and borrow identities.
//!
//! The sized byte view is checked against the byte-list receiver, requires a
//! compile-time size, and reports SEM052/SEM053 through the same view roots as
//! a tensor view. The two-argument copy-out window keeps its own contract.

use crate::test_support::{analyze_source_with_config, issue};

fn analyzed(source: &str) -> Vec<String> {
    analyzed_on(radix_target::Target::HirRust, source)
}

fn analyzed_on(target: radix_target::Target, source: &str) -> Vec<String> {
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
            format!(
                "{}:{}",
                crate::catalog_semantic::semantic_spec(d.kind).code,
                issue(d).unwrap_or("<no issue slug>")
            )
        })
        .collect()
}

const VIEW: &str = "main {\n    let list<b8> raw ← |00 01 02 03|\n    let ref list<b8, size 2> view ← raw.slice<size 2>(1)\n    print view[0]\n}\n";

#[test]
fn byte_slice_view_types_as_a_read_only_sized_view() {
    assert_eq!(analyzed(VIEW), Vec::<String>::new());
}

#[test]
fn the_two_argument_window_keeps_its_copy_contract() {
    let source = "main {\n    let list<b8> raw ← |00 01 02 03|\n    let list<b8> window ← raw.slice(1, 3) ⊥ |00|\n    print window[0]\n}\n";
    assert_eq!(analyzed(source), Vec::<String>::new());
}

#[test]
fn a_non_byte_receiver_is_refused() {
    let source = "main {\n    let list<int> raw ← [1, 2, 3]\n    let ref list<int, size 2> view ← raw.slice<size 2>(1)\n    print view[0]\n}\n";
    let issues = analyzed(source);
    assert_eq!(
        issues.first().map(String::as_str),
        Some("SEM011:slice_view_requires_byte_list"),
        "{issues:?}"
    );
}

#[test]
fn a_runtime_size_is_refused() {
    let source = "main {\n    let list<b8> raw ← |00 01 02 03|\n    let size n ← 2\n    print raw.slice<size n>(1).length()\n}\n";
    let issues = analyzed(source);
    assert_eq!(
        issues.first().map(String::as_str),
        Some("SEM011:slice_view_size_not_static"),
        "{issues:?}"
    );
}

#[test]
fn a_missing_size_is_refused() {
    let source = "main {\n    let list<b8> raw ← |00 01 02 03|\n    print raw.slice(1)\n}\n";
    assert_eq!(analyzed(source), ["SEM011:slice_view_size_required"]);
}

#[test]
fn a_non_byte_receiver_is_refused_before_the_lowering_gate() {
    let source =
        "main {\n    let list<int> raw ← [1, 2, 3]\n    print raw.slice<size 2>(1).length()\n}\n";
    let issues = analyzed_on(radix_target::Target::MirClif, source);
    assert_eq!(
        issues.first().map(String::as_str),
        Some("SEM011:slice_view_requires_byte_list"),
        "{issues:?}"
    );
    assert!(
        !issues
            .iter()
            .any(|i| i == "SEM011:slice_view_target_unsupported"),
        "{issues:?}"
    );
}

#[test]
fn a_runtime_size_is_refused_before_the_lowering_gate() {
    let source = "main {\n    let list<b8> raw ← |00 01 02 03|\n    let size n ← 2\n    print raw.slice<size n>(1).length()\n}\n";
    let issues = analyzed_on(radix_target::Target::MirClif, source);
    assert_eq!(
        issues.first().map(String::as_str),
        Some("SEM011:slice_view_size_not_static"),
        "{issues:?}"
    );
    assert!(
        !issues
            .iter()
            .any(|i| i == "SEM011:slice_view_target_unsupported"),
        "{issues:?}"
    );
}

#[test]
fn a_write_to_the_source_while_the_view_is_live_is_refused() {
    let source = "main {\n    mut list<b8> raw ← |00 01 02 03|\n    let ref list<b8, size 2> view ← raw.slice<size 2>(1)\n    raw[0] ← 9\n    print view[0]\n}\n";
    assert_eq!(analyzed(source), ["SEM052:write_while_borrowed"]);
}

#[test]
fn a_move_of_the_source_while_the_view_is_live_is_refused() {
    let source = "fn swallow(own list<b8> raw) → void { print raw[0] }\nmain {\n    let list<b8> raw ← |00 01 02 03|\n    let ref list<b8, size 2> view ← raw.slice<size 2>(1)\n    swallow(own raw)\n    print view[0]\n}\n";
    assert_eq!(analyzed(source), ["SEM053:cannot_move_while_borrowed"]);
}

#[test]
fn a_byte_view_decodes_as_an_endian_scalar_and_tensor_source() {
    for source in [
        "main {\n    let list<b8> raw ← |00 00 00 2a|\n    let u32 value ← raw.slice<size 4>(0) ↦ u32 via le\n    print value\n}\n",
        "main {\n    let list<b8> raw ← |00 00 00 2a|\n    let tensor<u32, [1]> value ← raw.slice<size 4>(0) ↦ tensor<u32, [1]> via le\n    print value[0]\n}\n",
    ] {
        assert_eq!(analyzed(source), Vec::<String>::new(), "{source}");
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
    let result = analyze_source_with_config(VIEW, config(radix_target::Target::MirClif));
    assert!(
        !result.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        result.diagnostics
    );
    for target in [
        radix_target::Target::MirWasm,
        radix_target::Target::MirStepper,
    ] {
        let result = analyze_source_with_config(VIEW, config(target));
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| issue(d) == Some("slice_view_target_unsupported")),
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
fn tensor_slice_view_refuses_lowering_on_host_and_rust() {
    let source = "fn window(tf32[4, 2] raw) → void {\n    let tf32[2, 2] result ← raw.slice<size 2>(1)\n}\nmain {}\n";
    for target in [radix_target::Target::MirClif, radix_target::Target::HirRust] {
        let issues = analyzed_on(target, source);
        assert!(
            issues
                .iter()
                .any(|i| i == "SEM011:tensor_slice_view_lowering_unsupported_not_yet"),
            "{target:?}: {issues:?}"
        );
    }
}

#[test]
fn tensor_slice_view_refuses_runtime_and_missing_sizes_before_lowering() {
    for (source, expected) in [
        (
            "fn window(tf32[4, 2] raw) → void {\n    let size n ← 2\n    print raw.slice<size n>(1)\n}\nmain {}\n",
            "SEM011:slice_view_size_not_static",
        ),
        (
            "fn window(tf32[4, 2] raw) → void {\n    print raw.slice(1)\n}\nmain {}\n",
            "SEM011:slice_view_size_required",
        ),
    ] {
        for target in [radix_target::Target::MirClif, radix_target::Target::HirRust] {
            let issues = analyzed_on(target, source);
            assert!(
                issues.iter().any(|i| i == expected),
                "{target:?}: {issues:?}"
            );
            assert!(
                !issues
                    .iter()
                    .any(|i| i == "SEM011:tensor_slice_view_lowering_unsupported_not_yet"),
                "{target:?}: {issues:?}"
            );
        }
    }
}
