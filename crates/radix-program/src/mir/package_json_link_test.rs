//! Exercise Norma JSON package linking for its internal lexer submodule calls.

use super::*;
#[cfg(feature = "interpreter")]
use radix_mir_interpreter::BufferHost;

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
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lib")
}

#[cfg(all(feature = "mir-clif", feature = "interpreter"))]
#[test]
fn package_mir_norma_json_links_and_runs_on_clif() {
    let (_dir, entry) = write_json_package("norma-json-link");
    let config = Config::default()
        .with_library_home(library_home())
        .with_target(radix_module::codegen::Target::MirClif);
    let mut host = BufferHost::default();
    run_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        &mut host,
    )
    .unwrap_or_else(|diagnostics| panic!("JSON should link and execute: {diagnostics:?}"));
    assert_eq!(
        host.stdout_lines,
        [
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
