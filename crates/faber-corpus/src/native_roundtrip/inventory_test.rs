//! Unit and real-reference-suite tests for `native_roundtrip::inventory`.
//!
//! Uses real `corpus/reference` files for `.fab` coverage and pure non-Faber unit inputs for
//! path validation, duplicate rejection, locale validation, and output determinism.

use super::{
    INVENTORY_SCHEMA_VERSION, InventoryEntry, ensure_unique_entries, resolve_case_filter,
    resolve_reader_locale, run_inventory, write_inventory_outputs,
};
use radix::module::driver::parse_file_frontmatter;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn locale_resolution_defaults_to_en_and_rejects_non_string_or_empty() {
    let default_locale = resolve_reader_locale(None, "no-frontmatter");
    assert_eq!(default_locale.as_deref(), Ok("en"));

    let la_frontmatter = parse_file_frontmatter("locale = \"la\"\n");
    assert!(la_frontmatter.is_ok());
    let la_locale = resolve_reader_locale(la_frontmatter.as_ref().ok(), "la-case");
    assert_eq!(la_locale.as_deref(), Ok("la"));

    let empty_frontmatter = parse_file_frontmatter("locale = \"\"\n");
    assert!(empty_frontmatter.is_ok());
    assert!(resolve_reader_locale(empty_frontmatter.as_ref().ok(), "empty-case").is_err());

    let bad_frontmatter = parse_file_frontmatter("locale = 42\n");
    assert!(bad_frontmatter.is_ok());
    assert!(resolve_reader_locale(bad_frontmatter.as_ref().ok(), "bad-case").is_err());
}

#[test]
fn duplicate_entries_fail_closed() {
    let entry = InventoryEntry {
        schema: INVENTORY_SCHEMA_VERSION,
        path: "corpus/reference/example.fab".to_owned(),
        case_id: "example.fab".to_owned(),
        input_sha256: "0".repeat(64),
        locale: "en".to_owned(),
        sections: vec!["toml".to_owned()],
        has_program: false,
        has_test_section: false,
        test_only: false,
        declared_diagnostic: None,
        declared_diagnostics: Vec::new(),
        reject_tokens: Vec::new(),
        bound_target: None,
        target_overrides: BTreeMap::new(),
        category: None,
        domain: None,
        check_only: false,
        no_expected: None,
    };
    assert!(ensure_unique_entries(&[entry.clone()]).is_ok());
    assert!(ensure_unique_entries(&[entry.clone(), entry]).is_err());
}

#[test]
fn case_filter_rejects_escape_absolute_and_non_fab() -> Result<(), String> {
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let repo = temp.path();
    let suite = repo.join("corpus/reference");
    fs::create_dir_all(&suite).map_err(|error| error.to_string())?;
    fs::write(
        suite.join("corpus.toml"),
        "version = 1\ncases_dir = \".\"\n",
    )
    .map_err(|error| error.to_string())?;
    fs::write(suite.join("note.txt"), "not a fab file").map_err(|error| error.to_string())?;

    let outside = repo.join("outside.fab");
    fs::write(&outside, "").map_err(|error| error.to_string())?;

    let repo_abs = fs::canonicalize(repo).map_err(|error| error.to_string())?;
    let suite_abs = fs::canonicalize(&suite).map_err(|error| error.to_string())?;

    assert!(resolve_case_filter(Path::new(""), Some(&repo_abs), &suite_abs).is_err());
    assert!(
        resolve_case_filter(
            Path::new("corpus/reference/../outside.fab"),
            Some(&repo_abs),
            &suite_abs
        )
        .is_err()
    );
    assert!(resolve_case_filter(&outside, Some(&repo_abs), &suite_abs).is_err());
    assert!(
        resolve_case_filter(
            Path::new("corpus/reference/note.txt"),
            Some(&repo_abs),
            &suite_abs
        )
        .is_err()
    );
    assert!(
        resolve_case_filter(
            Path::new("corpus/reference/missing.fab"),
            Some(&repo_abs),
            &suite_abs
        )
        .is_err()
    );

    #[cfg(unix)]
    {
        let link = suite.join("escape.fab");
        std::os::unix::fs::symlink(&outside, &link).map_err(|error| error.to_string())?;
        assert!(
            resolve_case_filter(
                Path::new("corpus/reference/escape.fab"),
                Some(&repo_abs),
                &suite_abs
            )
            .is_err()
        );
        assert!(run_inventory(&suite, None).is_err());
    }

    Ok(())
}

#[test]
fn reference_suite_inventory_reconciles_and_is_deterministic() -> Result<(), String> {
    let suite = repo_root().join("corpus/reference");
    let first = run_inventory(&suite, None)?;
    let second = run_inventory(&suite, None)?;
    assert_eq!(first, second);
    assert!(first.reconciliation.discrepancies.is_empty());
    assert_eq!(
        first.reconciliation.filesystem_fab_count,
        first.reconciliation.discovered_case_count
    );
    assert_eq!(
        first.reconciliation.filesystem_fab_count,
        first.reconciliation.inventoried_count
    );
    assert!(
        first
            .entries
            .windows(2)
            .all(|pair| pair[0].path < pair[1].path)
    );

    let out_a = tempfile::tempdir().map_err(|error| error.to_string())?;
    let out_b = tempfile::tempdir().map_err(|error| error.to_string())?;
    write_inventory_outputs(out_a.path(), &first)?;
    write_inventory_outputs(out_b.path(), &second)?;
    assert_eq!(
        fs::read(out_a.path().join("inventory.jsonl")).map_err(|error| error.to_string())?,
        fs::read(out_b.path().join("inventory.jsonl")).map_err(|error| error.to_string())?
    );
    assert_eq!(
        fs::read(out_a.path().join("reconciliation.json")).map_err(|error| error.to_string())?,
        fs::read(out_b.path().join("reconciliation.json")).map_err(|error| error.to_string())?
    );
    Ok(())
}

#[test]
fn reference_single_case_distinguishes_header_and_target_diagnostics() -> Result<(), String> {
    let suite = repo_root().join("corpus/reference");

    let test_only = run_inventory(
        &suite,
        Some(Path::new(
            "corpus/reference/case/sections/test-only-file.fab",
        )),
    )?;
    assert_eq!(test_only.entries.len(), 1);
    let row = test_only
        .entries
        .first()
        .ok_or_else(|| "missing test-only row".to_owned())?;
    assert!(row.test_only);
    assert!(row.has_test_section);
    assert!(!row.has_program);
    assert_eq!(row.sections, vec!["toml", "faber test"]);
    assert_eq!(row.locale, "en");

    let singular = run_inventory(
        &suite,
        Some(Path::new(
            "corpus/reference/reject/pilcrow/format-type-unsupported-reject.fab",
        )),
    )?;
    let singular_row = singular
        .entries
        .first()
        .ok_or_else(|| "missing singular diagnostic row".to_owned())?;
    assert_eq!(singular_row.declared_diagnostic.as_deref(), Some("E1145"));
    assert!(singular_row.declared_diagnostics.is_empty());
    assert_eq!(singular_row.reject_tokens, vec!["E1145"]);
    assert!(singular_row.check_only);

    let plural = run_inventory(
        &suite,
        Some(Path::new(
            "corpus/reference/reject/conversion-via-value-value-la/main.fab",
        )),
    )?;
    let plural_row = plural
        .entries
        .first()
        .ok_or_else(|| "missing plural diagnostics row".to_owned())?;
    assert_eq!(plural_row.locale, "la");
    assert!(plural_row.declared_diagnostic.is_none());
    assert_eq!(plural_row.declared_diagnostics, vec!["E1362"]);
    assert_eq!(plural_row.reject_tokens, vec!["E1362"]);

    let target_pin = run_inventory(
        &suite,
        Some(Path::new(
            "corpus/reference/smoke/sparsa/sparsa-codegen-smoke.fab",
        )),
    )?;
    let target_row = target_pin
        .entries
        .first()
        .ok_or_else(|| "missing target override row".to_owned())?;
    assert!(target_row.reject_tokens.is_empty());
    let c_override = target_row
        .target_overrides
        .get("c")
        .ok_or_else(|| "missing [case.targets.c] override".to_owned())?;
    assert!(c_override.rejects);
    assert_eq!(c_override.diagnostics, vec!["E1765"]);

    Ok(())
}

#[test]
fn cases_dir_parent_escape_and_symlink_escape_fail_closed() -> Result<(), String> {
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let suite = temp.path().join("suite");
    let other = temp.path().join("other");
    fs::create_dir_all(&suite).map_err(|error| error.to_string())?;
    fs::create_dir_all(&other).map_err(|error| error.to_string())?;

    let fixture_bytes =
        fs::read(repo_root().join("corpus/reference/case/sections/license-sections.fab"))
            .map_err(|error| error.to_string())?;
    fs::write(other.join("escape.fab"), &fixture_bytes).map_err(|error| error.to_string())?;

    fs::write(
        suite.join("corpus.toml"),
        "version = 1\ncases_dir = \"../other\"\n",
    )
    .map_err(|error| error.to_string())?;
    let parent_err = run_inventory(&suite, None);
    assert!(
        parent_err.is_err(),
        "expected cases_dir = \"../other\" to fail closed"
    );

    #[cfg(unix)]
    {
        let link_suite = temp.path().join("link-suite");
        fs::create_dir_all(&link_suite).map_err(|error| error.to_string())?;
        fs::write(
            link_suite.join("corpus.toml"),
            "version = 1\ncases_dir = \"linked\"\n",
        )
        .map_err(|error| error.to_string())?;
        std::os::unix::fs::symlink(&other, link_suite.join("linked"))
            .map_err(|error| error.to_string())?;
        let symlink_err = run_inventory(&link_suite, None);
        assert!(
            symlink_err.is_err(),
            "expected symlink cases_dir escaping suite root to fail closed"
        );
    }

    Ok(())
}
