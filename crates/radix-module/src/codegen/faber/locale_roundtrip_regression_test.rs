//! Round trips for filesystem imports and retained alias spellings.

use crate::Target;
use crate::driver::{Config, Session, reemit_faber};
use std::{fs, path::Path};

fn english_pack() -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap()
}

#[test]
fn filesystem_references_convert_and_return() {
    let en = english_pack();
    let en_session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(en.clone()),
    );
    for locale in crate::locale::installed_locale_registry().translated_ids() {
        let pack =
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale)).unwrap();
        let session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_resolved_locale_pack(pack.clone()),
        );
        for path in [
            "concept/async-fs-leget/async-solum-leget.fab",
            "concept/fs-lege-carpe-hauri/solum-lege-generic.fab",
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../corpus/reference")
                .join(path);
            let source = fs::read_to_string(&path).unwrap();
            let body = crate::driver::split_frontmatter(&source).unwrap().body;
            let out = reemit_faber(&en_session, &pack, path.to_str().unwrap(), body);
            assert!(out.success(), "{locale} {} outbound: {:?}", path.display(), out.diagnostics);
            let emitted = out.output.unwrap().code;
            assert!(emitted.contains("charta.temp_dir()"), "{locale}: {emitted}");
            assert!(emitted.contains("charta.write_file("), "{locale}: {emitted}");
            let back = reemit_faber(&session, &en, path.to_str().unwrap(), &emitted);
            assert!(
                back.success(),
                "{locale} {} return: {:?}\n{emitted}",
                path.display(),
                back.diagnostics
            );
            let returned = back.output.unwrap().code;
            assert!(returned.contains("charta.temp_dir()"), "{locale}: {returned}");
            assert!(returned.contains("charta.write_file("), "{locale}: {returned}");
            let read = if path.ends_with("async-solum-leget.fab") {
                "read_file_async"
            } else {
                "read_file"
            };
            assert!(returned.contains(&format!("charta.{read}<string>")), "{locale}: {returned}");
        }
    }
}

#[test]
fn expanded_alias_reference_formats() {
    let pack = english_pack();
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(pack.clone()),
    );
    let mut failures = Vec::new();
    for name in ["concept/range-head-sugar-en/optional-nested-direct-shared.fab"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference")
            .join(name);
        let source = fs::read_to_string(&path).unwrap();
        let body = crate::driver::split_frontmatter(&source).unwrap().body;
        let result = reemit_faber(&session, &pack, path.to_str().unwrap(), body);
        if !result.success() {
            failures.push(format!("{name}: {:?}", result.diagnostics));
            continue;
        }
        let output = result.output.unwrap().code;
        assert!(output.contains("InnerAlias item"), "{output}");
        let again = reemit_faber(&session, &pack, path.to_str().unwrap(), &output);
        assert!(again.success(), "{name}: {:?}", again.diagnostics);
        assert_eq!(output, again.output.unwrap().code);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn target_specific_range_references_format() {
    let pack = english_pack();
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(pack.clone()),
    );
    for name in [
        "concept/range-head-sugar-en/invalid-carried-aligned-length.fab",
        "concept/reducta-range-optional-en/reducta-range-optional-en.fab",
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference")
            .join(name);
        let source = fs::read_to_string(&path).unwrap();
        let body = crate::driver::split_frontmatter(&source).unwrap().body;
        let result = reemit_faber(&session, &pack, path.to_str().unwrap(), body);
        assert!(result.success(), "{name}: {:?}", result.diagnostics);
        let output = result.output.unwrap().code;
        let again = reemit_faber(&session, &pack, path.to_str().unwrap(), &output);
        assert!(again.success(), "{name}: {:?}", again.diagnostics);
        assert_eq!(output, again.output.unwrap().code);
    }
}
