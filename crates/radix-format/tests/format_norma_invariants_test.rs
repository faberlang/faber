//! Regression tests for formatter invariant gates (`E0046`, `E0048`, `E0049`)
//! across `preserve`, `canonical`, `compact`, and `common` styles (issue #96).

use radix_format::reemit_faber;
use radix_module::driver::{Config, FormatStyle, Session};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn format_inline(source: &str, style: FormatStyle) -> String {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load en pack");
    let config = Config::default()
        .with_resolved_locale_pack(pack.clone())
        .with_format_style(style);
    let session = Session::new(config);
    let result = reemit_faber(&session, &pack, "norma-invariants-probe.fab", source);
    assert!(
        result.success(),
        "{} format failed: {:?}\n--- source ---\n{source}",
        style.as_str(),
        result.diagnostics
    );
    result.output.expect("formatted output").code
}

fn format_file_with_style(rel_path: &str, style: FormatStyle) -> String {
    let full_path = repo_root().join(rel_path);
    let source = std::fs::read_to_string(&full_path).expect("read source file");
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load en pack");
    let config = Config::default()
        .with_resolved_locale_pack(pack.clone())
        .with_format_style(style);
    let session = Session::new(config);
    let name = full_path.to_string_lossy();
    let result = reemit_faber(&session, &pack, &name, &source);
    assert!(
        result.success(),
        "{rel_path} ({}) failed: {:?}",
        style.as_str(),
        result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| (d.code, &d.args))
            .collect::<Vec<_>>()
    );
    result.output.expect("formatted output").code
}

#[test]
fn conversion_fn_with_collapsed_let_conversion_assign_passes_all_styles() {
    let source = r#"class Wrapper {
    let string label
}

@ conversion
fn wrap_value(value raw) → Wrapper {
    let string label ← raw ↦ string ⊥ "fallback"
    return Wrapper { label ← label }
}
"#;
    for style in [
        FormatStyle::Preserve,
        FormatStyle::Compact,
        FormatStyle::Common,
        FormatStyle::Canonical,
    ] {
        let once = format_inline(source, style);
        let twice = format_inline(&once, style);
        assert_eq!(once, twice, "{} must be idempotent", style.as_str());
        if !style.is_preserve() {
            assert!(
                once.contains("let string label ↤ raw ⊥ \"fallback\""),
                "{} should collapse let conversion:\n{once}",
                style.as_str()
            );
        }
    }
}

#[test]
fn module_with_only_conversion_assign_fields_and_locals_registers_conversion_fault() {
    let source = r#"class Sample {
    let bool stale
    let signed age_ms
}

fn decode(value raw) → Sample {
    do {
        let map<string, value> fields ↤ raw
        return Sample { stale ← fields["stale"] ↦ bool, age_ms ← fields["age_ms"] ↦ signed }
    }
    catch err {
        panic "malformed: §"(err)
    }
}
"#;
    for style in [
        FormatStyle::Preserve,
        FormatStyle::Compact,
        FormatStyle::Common,
        FormatStyle::Canonical,
    ] {
        let once = format_inline(source, style);
        let twice = format_inline(&once, style);
        assert_eq!(once, twice, "{} must be idempotent", style.as_str());
        if !style.is_preserve() {
            assert!(
                once.contains("stale ↤ fields[\"stale\"]"),
                "{} should collapse field conversion:\n{once}",
                style.as_str()
            );
        }
    }
}

#[test]
fn canonical_class_member_marker_annotations_preserve_hir_meaning() {
    let source = r#"@ public
class Handle {
    @ private
    let signed id

    @ internal
    fn native_id() → signed {
        return self.id
    }

    @ private
    fn helper() → signed {
        return self.native_id()
    }
}
"#;
    for style in [
        FormatStyle::Preserve,
        FormatStyle::Compact,
        FormatStyle::Common,
        FormatStyle::Canonical,
    ] {
        let once = format_inline(source, style);
        let twice = format_inline(&once, style);
        assert_eq!(once, twice, "{} must be idempotent", style.as_str());
    }
}

#[test]
fn issue_96_norma_modules_format_cleanly_across_all_styles() {
    let files = [
        ("native/norma/src/fs.fab", Some("variant InvalidArgument")),
        ("native/norma/src/ir/wire.fab", Some("case List")),
        ("native/norma/src/kir.fab", Some("variant Invalid")),
        ("native/norma/src/kir/body_decode.fab", Some("case Invalid")),
        (
            "native/norma/src/websocket.fab",
            Some("variant InvalidArgument"),
        ),
        ("native/norma/src/fault.fab", None),
        ("native/norma/src/machine.fab", None),
        ("native/norma/src/db.fab", None),
        ("native/norma/src/ir/package.fab", None),
    ];
    for (path, expected_bare) in files {
        for style in [
            FormatStyle::Preserve,
            FormatStyle::Compact,
            FormatStyle::Common,
            FormatStyle::Canonical,
        ] {
            let emitted = format_file_with_style(path, style);
            assert!(
                !emitted.is_empty(),
                "{path} ({}) produced empty output",
                style.as_str()
            );
            if let Some(needle) = expected_bare {
                assert!(
                    emitted.contains(needle),
                    "{path} ({}) should preserve bare imported variant `{needle}`",
                    style.as_str()
                );
            }
        }
    }
}

#[test]
fn mixed_imported_variant_spellings_format_idempotently() {
    let path = "native/norma/src/lir/validate.fab";
    let full_path = repo_root().join(path);
    let source = std::fs::read_to_string(&full_path).expect("read source");
    let source = source.replacen("variant Ptr", "variant types.Ty.Ptr", 1);
    assert!(source.contains("variant Ptr"));
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let session = Session::new(
        Config::default()
            .with_resolved_locale_pack(pack.clone())
            .with_format_style(FormatStyle::Common),
    );
    let name = full_path.to_string_lossy();
    let format = |text: &str| {
        let result = reemit_faber(&session, &pack, &name, text);
        assert!(result.success(), "{:?}", result.diagnostics);
        result.output.unwrap().code
    };
    let once = format(&source);
    assert_eq!(once, format(&once));
    assert!(!format_file_with_style(path, FormatStyle::Common).is_empty());
}

#[test]
fn parameterized_space_formats_cleanly_under_all_styles() {
    // Regression for #4149: the parameterized `space Patch<size Side>`
    // declaration reported E0046 under `format --common` (and E0045 under
    // Preserve) because the revalidation fingerprints leaked hash-map
    // iteration order and analysis-local symbol/span identities for space
    // lookups and point types.
    let source = r#"space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
    fn samples() → size ∴ edge * edge * channels
    fn area() → size ∴ edge * channels
}

space Patches = Patch<size 16>

fn inspect(point<Patches> p) → unsigned {
    return p.samples()
}

fn read(point<Patch<size 8> { with edge ≼ 4 }> p) → unsigned {
    return (p.edge ↦ unsigned)
}

fn visit() → void {
    for from Patches at [i, j] let [e, c] {
        let unsigned ? ← e * e * c
    }

    for from Patches let p {
        let unsigned ? ← inspect(p)
    }
}

main {}
"#;
    for style in [
        FormatStyle::Preserve,
        FormatStyle::Compact,
        FormatStyle::Common,
        FormatStyle::Canonical,
    ] {
        let once = format_inline(source, style);
        let twice = format_inline(&once, style);
        assert_eq!(once, twice, "{} must be idempotent", style.as_str());
        assert!(
            once.contains("space Patch<size Side>"),
            "{} should keep the parameterized space declaration:\n{once}",
            style.as_str()
        );
        assert!(
            once.contains("space Patches = Patch<size 16>"),
            "{} should keep the specialized derived space:\n{once}",
            style.as_str()
        );
        assert!(
            once.contains("point<Patch<size 8> { with edge ≼ 4 }>"),
            "{} should keep the inline refined point constraint:\n{once}",
            style.as_str()
        );
    }
}

#[test]
fn spatium_reference_formats_cleanly_under_common_and_preserve() {
    for style in [FormatStyle::Preserve, FormatStyle::Common] {
        let emitted = format_file_with_style("corpus/reference/keyword/spatium/spatium.fab", style);
        assert!(
            emitted.contains("space Patch<size Side>"),
            "{} should keep the parameterized space declaration:\n{emitted}",
            style.as_str()
        );
        let twice = format_inline(&emitted, style);
        assert_eq!(emitted, twice, "{} must be idempotent", style.as_str());
    }
}
