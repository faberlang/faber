//! Round trips for filesystem imports and retained alias spellings.

use crate::driver::{Config, Session, reemit_faber};
use radix_module::Target;
use std::{fs, path::Path};

fn english_pack() -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .unwrap()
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
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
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
            assert!(
                out.success(),
                "{locale} {} outbound: {:?}",
                path.display(),
                out.diagnostics
            );
            let emitted = out.output.unwrap().code;
            assert!(emitted.contains("charta.temp_dir()"), "{locale}: {emitted}");
            assert!(
                emitted.contains("charta.write_file("),
                "{locale}: {emitted}"
            );
            let back = reemit_faber(&session, &en, path.to_str().unwrap(), &emitted);
            assert!(
                back.success(),
                "{locale} {} return: {:?}\n{emitted}",
                path.display(),
                back.diagnostics
            );
            let returned = back.output.unwrap().code;
            assert!(
                returned.contains("charta.temp_dir()"),
                "{locale}: {returned}"
            );
            assert!(
                returned.contains("charta.write_file("),
                "{locale}: {returned}"
            );
            let read = if path.ends_with("async-solum-leget.fab") {
                "read_file_async"
            } else {
                "read_file"
            };
            assert!(
                returned.contains(&format!("charta.{read}<string>")),
                "{locale}: {returned}"
            );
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

#[test]
fn heap_and_policy_float_methods_format_and_convert() {
    let en = english_pack();
    let la =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .unwrap();
    let source = concat!(
        "fn round_param<float F>(F x) → F {\n",
        "    return x.floor()\n",
        "}\n",
        "fn use_heap() → bool {\n",
        "    mut heap<signed> h ← empty\n",
        "    h.push(1)\n",
        "    let signed ∪ none top ← h.peek()\n",
        "    let signed ∪ none popped ← h.pop()\n",
        "    let signed len ← h.length()\n",
        "    let bool done ← h.isempty()\n",
        "    mut heap<string> hs ← empty\n",
        "    hs.push(\"a\")\n",
        "    let trapping<f64> t ← 1.5\n",
        "    let f64 floored ← t.floor()\n",
        "    let f64 raw ← 2.5\n",
        "    let f64 param_floored ← round_param(raw)\n",
        "    return done and len ≡ 0 and top ≢ null and popped ≢ null and floored ≺ param_floored and hs.length() ≡ 1\n",
        "}\n",
    );
    for style in [
        crate::driver::FormatStyle::Preserve,
        crate::driver::FormatStyle::Common,
    ] {
        let en_session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_format_style(style)
                .with_resolved_locale_pack(en.clone()),
        );
        let formatted = reemit_faber(&en_session, &en, "heap-format.fab", source);
        assert!(
            formatted.success(),
            "{style:?} en format: {:?}",
            formatted.diagnostics
        );
        let en_code = formatted.output.unwrap().code;
        assert!(en_code.contains("h.push(1)"), "{style:?}: {en_code}");
        assert!(
            !en_code.contains("__faber_glyph_round:"),
            "{style:?}: {en_code}"
        );

        let again = reemit_faber(&en_session, &en, "heap-format.fab", &en_code);
        assert!(
            again.success(),
            "{style:?} en reformat: {:?}",
            again.diagnostics
        );
        assert_eq!(en_code, again.output.unwrap().code);

        let to_la = reemit_faber(&en_session, &la, "heap-format.fab", source);
        assert!(to_la.success(), "{style:?} en->la: {:?}", to_la.diagnostics);
        let la_code = to_la.output.unwrap().code;
        assert!(la_code.contains("h.inice(1)"), "{style:?}: {la_code}");

        let la_session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_format_style(style)
                .with_resolved_locale_pack(la.clone()),
        );
        let back_en = reemit_faber(&la_session, &en, "heap-format.fab", &la_code);
        assert!(
            back_en.success(),
            "{style:?} la->en: {:?}",
            back_en.diagnostics
        );
        assert!(back_en.output.unwrap().code.contains("h.push(1)"));
    }
}
