//! Exercise Norma JSON package linking for its internal lexer submodule calls.

use super::*;

const ENTRY: &str = r#"+++ toml
locale = "en"

+++ faber
import from "norma:json"

main {
    do {
        let json doc ← json.parse("{\"n\":42}")
        print json.stringify(doc)

        let json flag ← json.parse("{\"ok\":true}")
        print json.stringify(flag)

        let json nested ← json.parse("  {\"a\":[ {\"b\":\"λ\"}, true, -12 ]} \n")
        print json.stringify(nested)

        let json empty ← json.parse("{\"z\":[[],{},[1,{\"x\":[]}]],\"a\":{}}")
        print json.stringify(empty)
    }
    catch err {
        print err
    }
}
"#;

fn write_json_package(label: &str) -> (crate::test_support::TestDir, PathBuf) {
    let dir = crate::test_support::test_temp_dir(label);
    let src = dir.join("pkg/src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("pkg/faber.toml"),
        r#"
[package]
name = "json-link"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .expect("write faber.toml");
    let entry = src.join("main.fab");
    fs::write(&entry, ENTRY).expect("write entry");
    (dir, entry)
}

fn library_home() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native")
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn package_mir_norma_json_links_and_runs_on_clif() {
    use super::clif_harness_test::{ClifPackageRequest, run_package_clif_jit};

    let (_dir, entry) = write_json_package("norma-json-link");
    let out =
        run_package_clif_jit(&ClifPackageRequest::entry(&entry).with_library_home(library_home()));
    assert_eq!(
        out.assert_ok(),
        &[
            "{\"n\":42}",
            "{\"ok\":true}",
            "{\"a\":[{\"b\":\"λ\"},true,-12]}",
            "{\"a\":{},\"z\":[[],{},[1,{\"x\":[]}]]}"
        ]
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn package_mir_norma_json_has_no_provider_call_gap() {
    let (_dir, entry) = write_json_package("norma-json-link-gap");
    let config = Config::default()
        .with_library_home(library_home())
        .with_target(radix_module::codegen::Target::MirClif);
    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let entry_id = radix_mir::MirNames::new(
                lowered.validated.program(),
                lowered.validated.validation().types.as_table(),
                &lowered.interner,
            )
            .explicit_entry_function()
            .expect("entry")
            .id;
            let verdict = radix_mir_clif::capability::classify_clif_reachable(
                &lowered.validated,
                Some(entry_id),
                &lowered.interner,
                None,
            );
            if let radix_types::vocabulary::Lowerability::Rejected(gaps) = verdict {
                let provider: Vec<_> = gaps
                    .iter()
                    .filter(|gap| gap.slug() == "provider_call")
                    .collect();
                assert!(
                    provider.is_empty(),
                    "internal lexer calls must link: {provider:?}"
                );
            }
        },
    )
    .unwrap_or_else(|diagnostics| panic!("JSON should link: {diagnostics:?}"));
}

#[test]
fn tensor_namespace_provenance_in_package_pipeline() {
    let (_dir, entry) = write_json_package("tensor-namespace-provenance");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let config = Config::default()
        .with_library_home(library_home())
        .with_target(radix_module::codegen::Target::MirClif);
    let seams = crate::test_support::test_mir_seams();
    let fixture = |name: &str| {
        fs::read_to_string(
            root.join("corpus/behavior/tensor")
                .join(name)
                .join("main.fab"),
        )
        .expect("read corpus case")
    };
    fs::write(&entry, fixture("tensor-concat-renamed-namespace")).unwrap();
    with_interpreted_lowered_package_mir(&config, &entry, &seams, |lowered| {
        let found = lowered.validated.program().functions.iter().any(|function| {
            function.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
                matches!(&statement.kind, radix_mir::MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorConcat))
            })
        });
        assert!(found, "renamed tensor bridge must lower to TensorConcat");
    }).unwrap_or_else(|diagnostics| panic!("tensor package should link: {diagnostics:?}"));

    fs::write(&entry, fixture("json-named-tensor-concat-rejects")).unwrap();
    let errors = with_interpreted_lowered_package_mir(&config, &entry, &seams, |_| ())
        .expect_err("JSON must not gain tensor intrinsics");
    assert!(
        errors.iter().any(|error| error.diagnostic_id
            == Some(radix_module::diagnostics::DiagnosticId::NamespaceMissingExport)),
        "{errors:?}"
    );
}
