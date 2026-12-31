//! Portable HIR and format re-emission tests exercising `radix-services` and `radix-format`
//! with `radix-module::driver::Config` and `Session`.

use std::fs;
use std::path::{Path, PathBuf};

use radix_diagnostics::DiagnosticId;
use radix_module::driver::{Config, Session};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};

fn en_locale_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("en"))
        .unwrap_or_else(|error| panic!("installed en pack loads: {error:?}"))
}

fn english_config() -> Config {
    Config::default()
        .with_dev_locale_root()
        .with_locale_pack(en_locale_pack())
}

struct LibraryHomeGuard(Option<PathBuf>);

impl LibraryHomeGuard {
    fn set(home: &Path) -> Self {
        let prev = radix_module::test_support::library_home_test_support::set_thread_library_home(
            Some(home.to_path_buf()),
        );
        Self(prev)
    }
}

impl Drop for LibraryHomeGuard {
    fn drop(&mut self) {
        radix_module::test_support::library_home_test_support::set_thread_library_home(
            self.0.take(),
        );
    }
}

#[cfg(feature = "hir-faber")]
#[test]
fn never_returning_export_reemits_without_a_skip() {
    let temp = radix_module::test_support::test_temp_dir("never-return-reemit");
    let home = temp.path();
    let provider = home.join("probe");
    fs::create_dir_all(provider.join("src")).expect("provider src");
    fs::write(
        provider.join("faber.toml"),
        r#"[package]
name = "probe"
[library]
provider = "probe"
[paths]
source = "src"
[build]
kind = "lib"
targets = ["rust"]
[reader]
locale = "en"
"#,
    )
    .expect("manifest");
    fs::write(
        provider.join("src/probe.fab"),
        r#"@ public
fn pid() → signed {
    return 0
}

@ public
fn exit_process(signed code) → never {
    panic "process exit returned unexpectedly"
}
"#,
    )
    .expect("lib");

    let app = home.join("app.fab");
    let source = r#"+++
locale = "en"
+++
import from "probe:probe"

main {
    let signed ? ← probe.pid()
}
"#;
    fs::write(&app, source).expect("app");
    let _guard = LibraryHomeGuard::set(home);

    let config = english_config();
    let pack = config.locale_pack.clone().expect("English pack");
    let session = Session::new(config);
    let reemit = radix_format::reemit_faber(&session, &pack, &app.display().to_string(), source);
    assert!(
        reemit.success(),
        "format re-emission must succeed: {:?}",
        reemit
            .diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.args.clone()))
            .collect::<Vec<_>>()
    );
    assert!(
        !reemit
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FileInterfaceExportSkipped)),
        "format re-emission must not skip exit_process: {:?}",
        reemit
            .diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.args.clone()))
            .collect::<Vec<_>>()
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn local_sibling_namespace_and_selective_class_import_unifies_without_w0027() {
    let temp = radix_module::test_support::test_temp_dir("sibling-class-export-149");
    let dir = temp.path();
    let schema = dir.join("schema.fab");
    let worker = dir.join("worker.fab");
    let main = dir.join("main.fab");
    fs::write(
        &schema,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nclass Item {\n    let string name\n}\n\n@ public\nfn make_item(string n) → Item {\n    return Item { name ← n }\n}\n",
    )
    .expect("write schema");
    fs::write(
        &worker,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./schema\" let schema\nimport from \"./schema\" let { Item }\n\n@ public\nfn run() → string {\n    let Item it ← schema.make_item(\"alpha\")\n    return it.name\n}\n",
    )
    .expect("write worker");
    let main_src = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./worker\" let worker\n\nmain {\n    assert worker.run() ≡ \"alpha\"\n}\n";
    fs::write(&main, main_src).expect("write main");

    let result = crate::check_diagnostics_for_source(&main.display().to_string(), main_src, false);
    assert!(
        result.success,
        "main importing worker with namespace+selective sibling class import must succeed: {:?}",
        result
            .diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.args.clone()))
            .collect::<Vec<_>>()
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FileInterfaceExportSkipped)),
        "must not emit W0027: {:?}",
        result.diagnostics
    );

    let hir = crate::emit_portable_hir_document(
        &Config::default(),
        &main.display().to_string(),
        main_src,
    );
    assert!(
        hir.is_ok(),
        "emit_portable_hir_document must succeed for carried sibling class providers: {:?}",
        hir.err()
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn deprecated_io_single_file_hir_accepts_faber_alias_in_norma_console() {
    let temp = radix_module::test_support::test_temp_dir("deprecated-io-faber-alias");
    let dir = temp.path();
    let main = dir.join("main.fab");
    let main_src = "print \"Salve, munde!\"\n";
    fs::write(&main, main_src).expect("write main");

    let config = english_config();
    let prepared = crate::try_prepare_executable_hir_artifact(
        &config,
        &main.display().to_string(),
        main_src,
        true,
    );
    assert!(
        prepared.is_ok(),
        "deprecated print must prepare executable HIR with faber:* imports in Norma console: {:?}",
        prepared.err()
    );
}
