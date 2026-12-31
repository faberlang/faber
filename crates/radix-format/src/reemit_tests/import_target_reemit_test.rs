//! Target-native imports survive authored-form re-emission (format).
//!
//! `importa <target> "<path>" …` binds the program to that build target. Before
//! authored-form emission was exempt from the target-binding refusal, `faber
//! format` refused these valid programs. Each case here re-emits the shipped
//! corpus exemplum through the exact `Target::HirFaber` pipeline `format`
//! drives and locks that the target word survives after `importa`, before the
//! path. The golden fixture is pinned byte-for-byte against its
//! `.format.expected` body.

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::locale::LocalePack;
use crate::reemit_faber;
use std::fs;
use std::path::{Path, PathBuf};

fn corpus_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus")
}

fn pack(locale: &str) -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
        .unwrap_or_else(|err| panic!("installed {locale} pack should load: {err:?}"))
}

fn reemit(relative_path: &str, locale: &str) -> String {
    let path = corpus_root().join(relative_path);
    let source =
        fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_dev_locale_root(),
    );
    let result = reemit_faber(
        &session,
        &pack(locale),
        path.to_str().expect("utf-8 path"),
        &source,
    );
    assert!(
        result.success(),
        "authored-form re-emit must accept {} and re-validate:\n{:?}",
        path.display(),
        result
            .diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.args.clone()))
            .collect::<Vec<_>>()
    );
    result
        .output
        .expect("successful re-emit must carry output")
        .code
}

/// Body of a `+++ … +++ faber` document: the program the emitter re-emits.
fn program_body(source: &str) -> &str {
    source
        .split_once("+++ faber\n")
        .map(|(_, body)| body)
        .unwrap_or(source)
}

#[test]
fn target_native_import_concepts_reemit_with_the_target_word() {
    let cases = [
        (
            "reference/concept/go-import-forced/go-import-forced.fab",
            "import go \"strings\" let s",
        ),
        (
            "reference/concept/go-target-bound/go-target-bound.fab",
            "import go \"math\" let m",
        ),
        (
            "reference/concept/ts-import-forced/ts-import-forced.fab",
            "import ts \"node:path\" let p",
        ),
        (
            "reference/concept/ts-target-bound/ts-target-bound.fab",
            "import ts \"node:path\" let p",
        ),
        (
            "reference/concept/python-import-condition/python-import-condition.fab",
            "import python \"math\" let m",
        ),
    ];
    for (relative_path, import_line) in cases {
        let emitted = reemit(relative_path, "en");
        assert!(
            emitted.contains(import_line),
            "{relative_path}: the target word must follow `import` and precede the path, got:\n{emitted}"
        );
    }
}

#[test]
fn target_native_import_format_fixture_matches_its_pinned_body() {
    let fixture = "format/reemit-import-target-bound.fab";
    let expected_path = corpus_root().join("format/reemit-import-target-bound.format.expected");
    let expected = fs::read_to_string(&expected_path)
        .unwrap_or_else(|err| panic!("read {}: {err}", expected_path.display()));
    let emitted = reemit(fixture, "en");
    assert_eq!(
        program_body(&expected),
        emitted,
        "the golden fixture body must be byte-identical to the pinned expectation"
    );
}
