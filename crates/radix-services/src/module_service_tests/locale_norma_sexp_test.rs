use radix_module::file_interface::{InterfaceLibraryIdentity, InterfaceMemberKind};
use radix_module::locale::load_library_locale_pack;
use std::path::PathBuf;

#[test]
fn norma_sexp_resolves_both_provider_identities() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/norma");
    let identities = [
        InterfaceLibraryIdentity {
            provider: "norma".into(),
            package: None,
            module_path: vec!["sexp".into()],
        },
        InterfaceLibraryIdentity {
            provider: "package".into(),
            package: Some("norma".into()),
            module_path: vec!["sexp".into()],
        },
    ];
    for (locale, parse, print) in [("en", "parse", "print"), ("la", "solve", "scribe")] {
        let pack = load_library_locale_pack(&root, locale).unwrap().unwrap();
        for identity in &identities {
            for (canonical, surface) in [("parse", parse), ("print", print)] {
                assert_eq!(
                    pack.library_member_surface(
                        identity,
                        None,
                        InterfaceMemberKind::Function,
                        canonical
                    ),
                    Some(surface)
                );
                assert_eq!(
                    pack.library_member_canonical(
                        identity,
                        None,
                        InterfaceMemberKind::Function,
                        surface
                    ),
                    Some(canonical)
                );
            }
        }
    }
}

#[test]
fn locale_norma_fs_lock_imports_resolve_in_both_locales() {
    use crate::diagnostics::DiagnosticId;
    use radix_module::file_interface::FileExportKind;

    let home = radix_module::test_support::in_tree_library_home().expect("library home");
    struct HomeGuard(Option<PathBuf>);
    impl Drop for HomeGuard {
        fn drop(&mut self) {
            radix_module::test_support::library_home_test_support::set_thread_library_home(
                self.0.take(),
            );
        }
    }
    let _guard = HomeGuard(
        radix_module::test_support::library_home_test_support::set_thread_library_home(Some(home)),
    );
    let temp = crate::test_support::test_temp_dir("norma-lock-locales");
    let path = temp.path().join("main.fab");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/norma");
    let identity = InterfaceLibraryIdentity {
        provider: "norma".into(),
        package: None,
        module_path: vec!["fs".into(), "lock".into()],
    };
    for (locale, import, main) in [
        ("en", "import from", "main"),
        ("la", "importa ex", "incipit"),
    ] {
        let pack = load_library_locale_pack(&root, locale).unwrap().unwrap();
        let source = format!(
            "+++ toml\nlocale = \"{locale}\"\n+++ faber\n{import} \"norma:fs/lock\" lock\n{main} {{\n    lock.acquire\n    lock.release\n    lock.with_lock\n}}\n"
        );
        std::fs::write(&path, &source).unwrap();
        let contract = radix_module::program::compile::import_contract_for_file_with_config(
            &path,
            &source,
            None,
            None,
            &radix_module::driver::Config::default(),
        );
        let interface = &contract.file_interfaces["lock"];
        for canonical in ["acquire", "release", "with_lock"] {
            assert!(matches!(
                interface.exports[canonical].kind,
                FileExportKind::Function(_)
            ));
            assert_eq!(
                pack.library_member_canonical(
                    &identity,
                    None,
                    InterfaceMemberKind::Function,
                    canonical
                ),
                Some(canonical)
            );
        }
        let config = crate::driver::Config::default().with_dev_locale_root();
        let result = crate::check_diagnostics_for_source_with_config(
            &path.display().to_string(),
            &source,
            false,
            None,
            None,
            &config,
        );
        assert!(result.success, "{locale}: {:?}", result.diagnostics);
        let bad = source.replace("lock.acquire", "lock.not_a_member()");
        std::fs::write(&path, &bad).unwrap();
        let result = crate::check_diagnostics_for_source_with_config(
            &path.display().to_string(),
            &bad,
            false,
            None,
            None,
            &config,
        );
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::NamespaceMissingExport)),
            "{locale}: {:?}",
            result.diagnostics
        );
        assert_eq!(DiagnosticId::NamespaceMissingExport.code(), "E0538");
    }
}
