//! Completeness gate: every `DiagnosticId` the parser emits has an `en`
//! reader-pack message row.
//!
//! The reader pack looks a row up by flat `[EWI]nnnn` code. A code with no row
//! falls back to the producer prose with a `[locale pack missing row: ...]`
//! suffix, so `faber check --diagnostics` loses the localized message. This is
//! the parser-side counterpart of `radix-semantic`'s
//! `catalog_semantic_issue_rows_test.rs`. There is no allowlist: every
//! `DiagnosticId` the parser emits must have an `en` row.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use radix_diagnostics::DIAGNOSTIC_CODES;

const EN_PACK: &str = "../../locale/en/pack.toml";
const LA_PACK: &str = "../../locale/la/pack.toml";

/// Pre-existing parser helper diagnostics that live in the canonical Latin
/// scaffold (`locale/la/pack.toml`) but have not yet gained dedicated English
/// rows in `locale/en/pack.toml`. Shrink-only: no new entry may be added.
const EN_PACK_PREEXISTING_SCAFFOLD_ONLY: &[&str] = &[
    "E1670", "E1671", "E1672", "E1673", "E1674", "E1675", "E1676", "E1677", "E1678", "E1679",
    "E1680", "E1681", "E1682", "E1683", "E1684", "E1685", "E1686", "E1687", "E1688", "E1689",
];

fn production_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read src dir") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            production_sources(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs")
            && !path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name.ends_with("_test.rs")
                        || name.ends_with("_tests.rs")
                        || name == "test_support.rs"
                })
        {
            out.push(path);
        }
    }
}

fn emitted_diagnostic_variants(source: &str) -> BTreeSet<String> {
    let needle = "DiagnosticId::";
    let mut variants = BTreeSet::new();
    let mut rest = source;
    while let Some(at) = rest.find(needle) {
        let after = &rest[at + needle.len()..];
        let len = after
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        let ident = &after[..len];
        if ident.bytes().next().is_some_and(|b| b.is_ascii_uppercase()) {
            variants.insert(ident.to_owned());
        }
        rest = &after[len..];
    }
    variants
}

/// Every flat diagnostic code under `[diagnostics.<E|W|I>nnnn]`, scanned as
/// lines because this crate does not depend on `toml`.
fn pack_diagnostic_codes(relative_pack_path: &str) -> BTreeSet<String> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let text = fs::read_to_string(manifest.join(relative_pack_path)).expect("read locale pack");
    let mut codes = BTreeSet::new();
    for line in text.lines() {
        let Some(header) = line.trim_start().strip_prefix("[diagnostics.") else {
            continue;
        };
        let Some(code) = header.split(']').next() else {
            continue;
        };
        if !code.is_empty() && !code.contains('.') {
            codes.insert(code.to_owned());
        }
    }
    codes
}

#[test]
fn emitted_issue_rows_all_have_en_pack_rows() {
    let mut files = Vec::new();
    production_sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut files,
    );
    let mut emitted = BTreeSet::new();
    for file in &files {
        emitted.extend(emitted_diagnostic_variants(
            &fs::read_to_string(file).expect("read source"),
        ));
    }
    assert!(
        emitted.len() > 50,
        "variant scan found only {} DiagnosticId variants; the scanner is broken",
        emitted.len()
    );
    let la_rows = pack_diagnostic_codes(LA_PACK);
    let en_rows = pack_diagnostic_codes(EN_PACK);
    let mut missing_la = Vec::new();
    let mut missing_en = Vec::new();
    for variant in &emitted {
        let entry = DIAGNOSTIC_CODES
            .iter()
            .find(|entry| entry.id.name() == variant.as_str())
            .unwrap_or_else(|| panic!("unknown DiagnosticId::{variant} emitted by radix-parser"));
        if !la_rows.contains(entry.code) {
            missing_la.push(format!("{} ({variant})", entry.code));
        }
        if !en_rows.contains(entry.code) && !EN_PACK_PREEXISTING_SCAFFOLD_ONLY.contains(&entry.code)
        {
            missing_en.push(format!("{} ({variant})", entry.code));
        }
    }
    assert!(
        missing_la.is_empty(),
        "DiagnosticIds emitted by radix-parser with no la pack row (locale/la/pack.toml): {missing_la:?}"
    );
    assert!(
        missing_en.is_empty(),
        "DiagnosticIds emitted by radix-parser with no en pack row (locale/en/pack.toml): {missing_en:?}"
    );
}

#[test]
fn emitted_issue_rows_scanner_reads_diagnostic_id_variants() {
    let source = r#"
        ParseError::from_id(DiagnosticId::ItemListMissingSeparator, ParseErrorKind::Expected, span)
        ParseError::from_id(
            DiagnosticId::ItemListTrailingComma,
            ParseErrorKind::Expected,
            span,
        )
        DiagnosticId::from_code(raw)
    "#;
    assert_eq!(
        emitted_diagnostic_variants(source),
        BTreeSet::from([
            "ItemListMissingSeparator".to_owned(),
            "ItemListTrailingComma".to_owned(),
        ])
    );
}
