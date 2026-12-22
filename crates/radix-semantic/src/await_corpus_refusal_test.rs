//! The en-surface await corpus twins refuse exactly as their headers pin.
//!
//! `corpus/behavior/async-await/rejects-await-array-operand/main.fab` is the
//! en twin of the la `rejects-exspecta-array-operand` case: a print statement
//! whose `await` operand is an array literal is a nested use, refused with
//! E1850. The corpus runner proves the refusal end to end; this harness proves
//! the shipped file reaches it through the production analysis entry point
//! with the real locale pack, so a surface misspelling (which lexes as an
//! unknown identifier and reports E0510 instead) cannot hide behind the
//! header. The la sibling is checked alongside it, pinning the parity the two
//! cases claim.

use crate::locale::{LocalePack, workspace_locale_pack_path};
use crate::test_support::analyze_source_with_config;
use radix_target::Target;
use std::fs;
use std::path::PathBuf;

fn standalone_config(locale_id: &str) -> crate::PassConfig {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(workspace_locale_pack_path(locale_id))
            .expect("load the corpus locale pack"),
    );
    config
}

/// The Faber source of a sectioned corpus case file (`+++ faber` section).
fn faber_section(text: &str) -> String {
    let mut source = String::new();
    let mut in_faber = false;
    for line in text.lines() {
        if let Some(tag) = line.strip_prefix("+++ ") {
            in_faber = tag.trim() == "faber";
            continue;
        }
        if in_faber {
            source.push_str(line);
            source.push('\n');
        }
    }
    source
}

fn case_error_codes(path: &PathBuf, locale_id: &str) -> Vec<String> {
    let text = fs::read_to_string(path).unwrap_or_else(|err| panic!("read {path:?}: {err}"));
    let fixture = analyze_source_with_config(&faber_section(&text), standalone_config(locale_id));
    fixture
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .map(|diagnostic| {
            diagnostic
                .diagnostic_id
                .map(|id| id.code().to_string())
                .unwrap_or_default()
        })
        .collect()
}

#[test]
fn await_array_operand_twins_pin_the_statement_boundary_refusal() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/async-await");
    for (dir, locale_id) in [
        ("rejects-await-array-operand", "en"),
        ("rejects-exspecta-array-operand", "la"),
    ] {
        let codes = case_error_codes(&base.join(dir).join("main.fab"), locale_id);
        assert_eq!(
            codes,
            vec!["E1850".to_string()],
            "{dir} must refuse with exactly its pinned diagnostic"
        );
    }
}

#[test]
fn contextual_assignment_and_template_locale_regressions() {
    for (locale, source) in [
        (
            "en",
            "fn forma() → signed { return 1 }\nfn any() → signed { return 1 }\nfn json() → signed { return 1 }\nfn map() → signed { return 1 }\nfn range() → signed { return 1 }\nmain { mut signed schema ← 1\n schema ← schema + 1\n let signed x ← forma()\n }",
        ),
        ("en", "main { let forma patch ← `hello`\n }"),
        (
            "en",
            "class C { let signed spread }\nmain { let C c ← C { spread ← 1 }\n }",
        ),
        ("la", "incipit { varia signatus si ← 1\n si ← si + 1\n }"),
        (
            "en",
            "fn forma() → signed { return 1 }\nmain { let forma patch ← `hello`\n let signed x ← forma()\n }",
        ),
        (
            "en",
            "main { let signed sin ← 1\n let f64 x ← 1.0.sin()\n }",
        ),
    ] {
        let fixture = analyze_source_with_config(source, standalone_config(locale));
        assert!(
            fixture.result.success(),
            "{locale}: {:?}",
            fixture.diagnostics
        );
    }
    let fixture = analyze_source_with_config(
        "fn forma() → signed { return 1 }\nmain { let signed x ← forma() }",
        standalone_config("en"),
    );
    let hir = fixture.hir.as_ref().expect("hir");
    assert!(!hir.items.iter().any(|item| matches!(&item.kind, radix_hir::HirItemKind::Struct(s) if fixture.interner.resolve(s.name) == "forma")));
    let typed = analyze_source_with_config(
        "fn keep(forma value) → forma { return value }",
        standalone_config("en"),
    );
    assert!(typed.result.success(), "{:?}", typed.diagnostics);
    assert!(typed.hir.as_ref().expect("hir").items.iter().any(|item| matches!(&item.kind, radix_hir::HirItemKind::Struct(s) if typed.interner.resolve(s.name) == "forma")));
    let latin = analyze_source_with_config(
        "functio forma() → signatus { redde 1 }",
        standalone_config("la"),
    );
    assert!(
        !latin.result.success(),
        "Latin builtin collision must remain"
    );
    let fixture = analyze_source_with_config(
        "main { let signed sin ← 1\n let _ x ← sin(1.0)\n }",
        standalone_config("en"),
    );
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id.is_some_and(|id| id.code() == "E0504")),
        "{:?}",
        fixture.diagnostics
    );
}
