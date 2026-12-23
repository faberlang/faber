//! Each rejection case the CPU `clif-jit` corpus lane observed failing or refused is
//! refused, in its own locale and with the workspace library home, by the diagnostic
//! its header declares.

/// The rejection cases, relative to `corpus/`.
const CASES: &[&str] = &[
    "reference/annotation/cursor/cursor.fab",
    "reference/annotation/futura/futura-braced.fab",
    "reference/annotation/futura/futura.fab",
    "reference/case/sections/compile-time-reject.fab",
    "reference/concept/python-import-conversion-required/python-import-conversion-required.fab",
    "reference/concept/python-import-impossible-coercion/python-import-impossible-coercion.fab",
    "reference/concept/range-head-sugar-en/invalid-effectful-reduction-body.fab",
    "reference/concept/range-head-sugar-en/invalid-lockstep-descending-step-mismatch.fab",
    "reference/concept/range-head-sugar-en/invalid-lockstep-empty-mismatch.fab",
    "reference/concept/range-head-sugar-en/invalid-lockstep-full-width-mismatch.fab",
    "reference/concept/range-head-sugar-en/invalid-lockstep-implied-descending-mismatch.fab",
    "reference/concept/range-head-sugar-en/invalid-lockstep-implied-mismatch.fab",
    "reference/concept/range-head-sugar-en/invalid-lockstep-reduction-mismatch.fab",
    "reference/concept/range-head-sugar-en/invalid-static-aligned-empty.fab",
    "reference/concept/range-head-sugar-la/invalid-lockstep-empty-first.fab",
    "reference/concept/range-head-sugar-la/invalid-lockstep-empty-later.fab",
    "reference/concept/range-head-sugar-la/invalid-lockstep-implied-descending-mismatch.fab",
    "reference/concept/ts-import-conversion-required/ts-import-conversion-required.fab",
    "reference/concept/ts-import-impossible-coercion/ts-import-impossible-coercion.fab",
    "reference/kernel/circled-times/glyph-outer-proof.fab",
    "reference/kernel/cross/glyph-cross-proof.fab",
    "reference/keyword/importa/import-missing-member-reject.fab",
    "reference/keyword/importa/private-reject.fab",
    "reference/keyword/importa/selective-missing-reject.fab",
    "reference/keyword/numerus/sized-family-error.fab",
    "reference/keyword/protecta/protecta.fab",
    "reference/keyword/rumpe/rumpe-top-level-error.fab",
    "reference/method/tensor/axis-builtins-reject.fab",
    "reference/operator-group/conversion/conversio-lista-to-bounded-textus.fab",
    "reference/reject/-/arith-string-reject.fab",
    "reference/reject/empty-union-declaration/empty-union-declaration-reject.fab",
    "reference/reject/payload-variant-requires-constructor/payload-variant-reject.fab",
    "reference/reject/verte-source-not-constructor/ignotum-to-list-reject.fab",
];

/// The executable cases from the same consolidated list, relative to `corpus/`.
const EXECUTABLE_CASES: &[&str] = &[
    "reference/concept/dimension-peer/dimension-peer-kernel.fab",
    "reference/concept/reducta-axis-rank3-en/reducta-axis-rank3-en.fab",
    "reference/concept/reducta-pro-multikey-en/reducta-pro-multikey-en.fab",
    "reference/concept/reducta-pro-multikey/reducta-pro-multikey.fab",
    "reference/concept/reducta-pro/reducta-pro.fab",
    "reference/concept/reduction-outer-locals/reduction-outer-locals.fab",
    "reference/conversio/bits/bits-byte-order-noop.fab",
    "reference/conversio/bits/bits-tensor-bytes.fab",
    "reference/kernel/offset-row-write.fab",
    "reference/kernel/size-generic-axis-reduction/size-generic-axis-reduction.fab",
    "reference/keyword/itera-filum-control-flow/filum-control-flow.fab",
    "reference/keyword/itera/apud-range-comma-head.fab",
    "reference/keyword/itera/filum-flattened-row.fab",
    "reference/keyword/itera/filum-invariant-row.fab",
    "reference/keyword/itera/filum-lockstep-head.fab",
    "reference/keyword/itera/filum-nested-head.fab",
    "reference/keyword/itera/filum-nested.fab",
    "reference/keyword/scan/binder-conversio-scan.fab",
    "reference/keyword/scan/grouped-and-descending.fab",
    "reference/keyword/scan/scan.fab",
];

/// The `E####` tokens a case header declares through `diagnostics = [...]` or
/// `diagnostic = "..."`.
fn declared_tokens(header: &str) -> Vec<String> {
    header
        .lines()
        .filter(|line| {
            let line = line.trim_start();
            line.starts_with("diagnostics =") || line.starts_with("diagnostic =")
        })
        .flat_map(|line| line.split(|character: char| !character.is_ascii_alphanumeric()))
        .filter(|token| token.starts_with('E') && token.len() == 5)
        .map(str::to_owned)
        .collect()
}

#[test]
fn reference_rejection_cases_refuse_with_their_declared_diagnostic() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/");
    let home = Some(std::path::PathBuf::from(format!("{}/../../native", env!("CARGO_MANIFEST_DIR"))));
    let previous = crate::import_resolve::library_home_test_support::set_thread_library_home(home);
    let mut mismatches = Vec::new();
    for case in CASES {
        let path = std::fs::canonicalize(format!("{root}{case}")).expect("case file");
        let text = std::fs::read_to_string(&path).expect("case text");
        let (header, body) = text.split_once("+++ faber\n").expect("faber section");
        let body = body.split_once("\n+++ ").map_or(body, |(body, _)| body);
        let mut config = crate::driver::Config::default().with_target(crate::codegen::Target::MirClif);
        if header.contains("locale = \"la\"") {
            config = config.with_latin_locale();
        }
        let session = crate::driver::Session::new(config);
        let declared = declared_tokens(header);
        let refused = crate::program::analyze_prepared_program_path(&session, &path, body)
            .err()
            .map(|diagnostics| {
                diagnostics
                    .iter()
                    .filter_map(|diagnostic| diagnostic.code.clone())
                    .filter(|code| code.starts_with('E'))
                    .collect::<Vec<_>>()
            });
        match refused {
            Some(codes) if !declared.is_empty() && declared.iter().all(|token| codes.contains(&token.as_str())) => {}
            Some(codes) => mismatches.push(format!("{case}: refused with {codes:?}, declared {declared:?}")),
            None => mismatches.push(format!("{case}: compiled, declared {declared:?}")),
        }
    }
    crate::import_resolve::library_home_test_support::set_thread_library_home(previous);
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn reference_executable_cases_analyze_cleanly() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/");
    let home = Some(std::path::PathBuf::from(format!("{}/../../native", env!("CARGO_MANIFEST_DIR"))));
    let previous = crate::import_resolve::library_home_test_support::set_thread_library_home(home);
    let mut failures = Vec::new();
    for case in EXECUTABLE_CASES {
        let path = std::fs::canonicalize(format!("{root}{case}")).expect("case file");
        let text = std::fs::read_to_string(&path).expect("case text");
        let (header, body) = text.split_once("+++ faber\n").expect("faber section");
        let body = body.split_once("\n+++ ").map_or(body, |(body, _)| body);
        let mut config = crate::driver::Config::default().with_target(crate::codegen::Target::MirClif);
        if header.contains("locale = \"la\"") {
            config = config.with_latin_locale();
        }
        let session = crate::driver::Session::new(config);
        if let Err(diagnostics) = crate::program::analyze_prepared_program_path(&session, &path, body) {
            let codes: Vec<_> = diagnostics
                .iter()
                .filter_map(|diagnostic| diagnostic.code.clone())
                .collect();
            failures.push(format!("{case}: executable case refused: {codes:?}"));
        }
    }
    crate::import_resolve::library_home_test_support::set_thread_library_home(previous);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn go_json_and_output_word_cases_refuse_with_pinned_diagnostics() {
    let cases = [
        ("json/literal-duplicate-key-reject.fab", "E1182"),
        ("json/literal-identifier-reject.fab", "E0278"),
        ("json/literal-trailing-comma-reject.fab", "E0175"),
        ("json/literal-unquoted-key-reject.fab", "E0188"),
        ("keyword-as-ident/print-stmt-fn-la.fab", "E0507"),
        ("keyword-as-ident/print-stmt-fn.fab", "E0507"),
        ("keyword-as-ident/print-stmt-import.fab", "E0507"),
        ("keyword-as-ident/print-stmt-local.fab", "E0507"),
        ("keyword-as-ident/print-stmt-parameter.fab", "E0507"),
    ];
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/reject");
    let home = Some(std::path::PathBuf::from(format!("{}/../../native", env!("CARGO_MANIFEST_DIR"))));
    let previous = crate::import_resolve::library_home_test_support::set_thread_library_home(home);
    let mut failures = Vec::new();
    for (case, expected) in cases {
        let path = std::fs::canonicalize(root.join(case)).expect("case file");
        let text = std::fs::read_to_string(&path).expect("case text");
        let (header, body) = text.split_once("+++ faber\n").expect("faber section");
        let header: toml::Value = toml::from_str(header.trim_start_matches("+++ toml\n")).expect("header");
        let pins = header["case"]["targets"]["go"]["diagnostics"]
            .as_array()
            .expect("Go pins");
        assert_eq!(pins, &[toml::Value::String(expected.to_owned())], "{case}");
        let mut config = crate::driver::Config::default().with_target(crate::codegen::Target::HirGo);
        if header["locale"].as_str() == Some("la") {
            config = config.with_latin_locale();
        }
        let session = crate::driver::Session::new(config);
        match crate::program::analyze_prepared_program_path(&session, &path, body) {
            Err(diagnostics) if diagnostics.iter().any(|d| d.code == Some(expected)) => {}
            Err(diagnostics) => failures.push(format!("{case}: expected {expected}, got {diagnostics:?}")),
            Ok(_) => failures.push(format!("{case}: accepted, expected {expected}")),
        }
    }
    crate::import_resolve::library_home_test_support::set_thread_library_home(previous);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
