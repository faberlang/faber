//! Genus member visibility across real file and package seams.
//!
//! A `genus` exported from another file keeps its member visibility through
//! the file interface. `@ privata` members are module-scoped (refused to every
//! importer); `@ interna` members admit same-package importers only. Both
//! `Genus { ... }` and `Genus { ... } ex source` require every instance field
//! to be visible at the site.

use crate::diagnostics::DiagnosticId;
use crate::import_resolve::library_home_test_support;
use crate::services::{CheckDiagnosticsResult, check_diagnostics_for_source_with_locale_pack};
use std::fs;
use std::path::{Path, PathBuf};

/// The built-in Latin (`la`) reader pack: the canonical surface these tests
/// are written in.
fn la_pack() -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
        .expect("installed la pack should load")
}

fn temp_dir(label: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = crate::test_support::test_temp_dir(&format!("member-privacy-{label}"));
    let path = dir.path().to_path_buf();
    (dir, path)
}

struct LibraryHomeGuard {
    previous: Option<PathBuf>,
}

impl LibraryHomeGuard {
    fn set(home: &Path) -> Self {
        let previous = library_home_test_support::set_thread_library_home(Some(home.to_path_buf()));
        Self { previous }
    }
}

impl Drop for LibraryHomeGuard {
    fn drop(&mut self) {
        library_home_test_support::set_thread_library_home(self.previous.take());
    }
}

const TARGET_SOURCE: &str = r"
@ publica
genus Arca {
    @ privata
    varia signatus secretum
    @ interna
    varia signatus domesticum
    varia signatus apertum

    @ privata
    functio occulta() → vacuum {
    }

    @ interna
    functio domestica() → vacuum {
    }
}

@ publica
functio fac_arcam() → Arca {
    varia Arca a ← Arca { secretum = 1, domesticum = 2, apertum = 3 }
    a.occulta()
    redde a
}

@ publica
genus Domestica {
    @ interna
    varia signatus domesticum
    varia signatus apertum

    @ interna
    functio domestica() → vacuum {
    }
}

@ publica
functio fac_domesticam() → Domestica {
    redde Domestica { domesticum = 2, apertum = 3 }
}
";

fn write_lib(root: &Path) {
    fs::create_dir_all(root.join("src")).expect("src");
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"probe\"\n[library]\nprovider = \"probe\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    )
    .expect("manifest");
    fs::write(root.join("src/probe.fab"), TARGET_SOURCE).expect("lib");
}

fn consumer(import: &str, body: &str) -> String {
    format!("importa ex \"{import}\" probe\nincipit {{\n{body}\n}}\n")
}

fn check_same_package(body: &str) -> CheckDiagnosticsResult {
    let (_td, root) = temp_dir("same");
    write_lib(&root);
    let path = root.join("src/consumer.fab");
    let source = consumer("./probe", body);
    fs::write(&path, &source).expect("consumer");
    check_diagnostics_for_source_with_locale_pack(&path.display().to_string(), &source, false, Some(&la_pack()), None)
}

fn check_cross_package(body: &str) -> CheckDiagnosticsResult {
    let (_td, home) = temp_dir("cross");
    write_lib(&home.join("probe"));
    let path = home.join("app.fab");
    let source = consumer("probe:probe", body);
    fs::write(&path, &source).expect("app");
    let _guard = LibraryHomeGuard::set(&home);
    check_diagnostics_for_source_with_locale_pack(&path.display().to_string(), &source, false, Some(&la_pack()), None)
}

fn assert_id(result: &CheckDiagnosticsResult, id: DiagnosticId, owner: &str) {
    assert!(!result.success, "expected {id:?}: {:?}", result.diagnostics);
    let diag = result
        .diagnostics
        .iter()
        .find(|diag| diag.diagnostic_id == Some(id))
        .unwrap_or_else(|| panic!("missing {id:?}: {:?}", result.diagnostics));
    assert!(
        diag.args
            .iter()
            .any(|arg| arg.name == "owner" && arg.value == owner),
        "{diag:?}"
    );
}

fn assert_clean(result: &CheckDiagnosticsResult) {
    assert!(result.success, "{:?}", result.diagnostics);
}

#[test]
fn constructor_function_exposes_opaque_private_class_across_either_seam() {
    let body = "  sit probe.Arca a ← probe.fac_arcam()\n  nota a.apertum";
    assert_clean(&check_same_package(body));
    assert_clean(&check_cross_package(body));
}

#[test]
fn internal_members_and_construction_admit_the_same_package() {
    assert_clean(&check_same_package(
        "  varia probe.Domestica d ← probe.Domestica { domesticum = 2, apertum = 3 }\n  d.domesticum ← 4\n  nota d.domesticum\n  d.domestica()\n  sit probe.Domestica e ← probe.Domestica { apertum = 9 } ex d\n  nota e.domesticum",
    ));
}

#[test]
fn internal_members_and_construction_reject_another_package() {
    assert_id(
        &check_cross_package("  sit probe.Domestica d ← probe.fac_domesticam()\n  nota d.domesticum"),
        DiagnosticId::MemberInternalRead,
        "Domestica",
    );
    assert_id(
        &check_cross_package("  varia probe.Domestica d ← probe.fac_domesticam()\n  d.domesticum ← 4"),
        DiagnosticId::MemberInternalWrite,
        "Domestica",
    );
    assert_id(
        &check_cross_package("  sit probe.Domestica d ← probe.fac_domesticam()\n  d.domestica()"),
        DiagnosticId::MemberInternalCall,
        "Domestica",
    );
    assert_id(
        &check_cross_package("  sit probe.Domestica d ← probe.Domestica { domesticum = 2, apertum = 3 }"),
        DiagnosticId::MemberInternalConstruct,
        "Domestica",
    );
    assert_id(
        &check_cross_package(
            "  sit probe.Domestica d ← probe.fac_domesticam()\n  sit probe.Domestica e ← probe.Domestica { apertum = 9 } ex d",
        ),
        DiagnosticId::MemberInternalConstruct,
        "Domestica",
    );
}

#[test]
fn private_members_and_construction_reject_every_importer() {
    assert_id(
        &check_same_package("  sit probe.Arca a ← probe.fac_arcam()\n  nota a.secretum"),
        DiagnosticId::MemberPrivateRead,
        "Arca",
    );
    assert_id(
        &check_cross_package("  varia probe.Arca a ← probe.fac_arcam()\n  a.secretum ← 4"),
        DiagnosticId::MemberPrivateWrite,
        "Arca",
    );
    assert_id(
        &check_same_package("  sit probe.Arca a ← probe.fac_arcam()\n  a.occulta()"),
        DiagnosticId::MemberPrivateCall,
        "Arca",
    );
    assert_id(
        &check_same_package("  sit probe.Arca a ← probe.Arca { secretum = 1, domesticum = 2, apertum = 3 }"),
        DiagnosticId::MemberPrivateConstruct,
        "Arca",
    );
    assert_id(
        &check_same_package(
            "  sit probe.Arca a ← probe.fac_arcam()\n  sit probe.Arca b ← probe.Arca { apertum = 9 } ex a",
        ),
        DiagnosticId::MemberPrivateConstruct,
        "Arca",
    );
    assert_id(
        &check_cross_package(
            "  sit probe.Arca a ← probe.fac_arcam()\n  sit probe.Arca b ← probe.Arca { apertum = 9 } ex a",
        ),
        DiagnosticId::MemberPrivateConstruct,
        "Arca",
    );
}
