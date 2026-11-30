//! Reader-pack rendering proof for structured type-parser token contracts.
//!
//! The production locale resolver consumes parser facts without prose recovery.

use radix_diagnostics::{Diagnostic, DiagnosticArg};
use radix_lexer::lex_with_locale_pack;
use radix_parser::{ParseErrorKind, parse};
use radix_semantic::locale::LocalePack;
use std::path::PathBuf;

const TYPE_ISSUES: [&str; 9] = [
    "type_arguments_end",
    "function_type_start",
    "function_type_parameters_end",
    "function_type_return_arrow",
    "numeric_wrapper_start",
    "tuple_type_label_separator",
    "ratio_type_label_separator",
    "shape_dimensions_end",
    "shape_parenthesis_end",
];

fn load_pack(locale: &str) -> LocalePack {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../locale")
        .join(locale)
        .join("pack.toml");
    LocalePack::from_toml_path(path).expect("validated reference pack")
}

#[test]
fn parser_type_diagnostic_resolves_through_two_locale_templates() {
    let source = "incipit { sit atomic<numerus value ← 0 }";
    let parsed = parse(lex_with_locale_pack(source, &load_pack("la")));
    let error = parsed
        .errors
        .iter()
        .find(|error| error.kind == ParseErrorKind::Expected)
        .expect("missing type delimiter");
    let expected_args = vec![DiagnosticArg::new("issue", "type_arguments_end")];
    assert_eq!(error.args, expected_args);
    let diagnostic = Diagnostic::error("PARSE001")
        .with_code("PARSE001")
        .with_args(error.args.clone())
        .with_span(error.span);
    assert_eq!(diagnostic.code, Some("PARSE001"));
    assert_eq!(diagnostic.args, expected_args);
    for locale in ["en", "hi"] {
        let pack = load_pack(locale);
        assert!(
            pack.diagnostics["PARSE001"]
                .issues
                .contains_key("type_arguments_end"),
            "{locale}.type_arguments_end must have an explicit issue row"
        );
        pack.render_diagnostic_text(&diagnostic)
            .expect("render")
            .expect("template");
    }
}

#[test]
fn type_issue_rows_are_complete_and_renderable_in_all_reference_packs() {
    let mut checked = 0;
    for locale in ["en", "la", "ar", "hi", "vi", "th-TH", "zh-Hans", "zh-Hant"] {
        let pack = load_pack(locale);
        let rows = &pack.diagnostics["PARSE001"].issues;
        for issue in TYPE_ISSUES {
            assert!(
                rows.contains_key(issue),
                "{locale}.{issue} must have an explicit issue row, not use the base fallback"
            );
            let diagnostic = Diagnostic::error("PARSE001")
                .with_code("PARSE001")
                .with_args(vec![DiagnosticArg::new("issue", issue)]);
            assert_eq!(diagnostic.code, Some("PARSE001"), "{locale}.{issue}");
            assert_eq!(
                diagnostic.args,
                vec![DiagnosticArg::new("issue", issue)],
                "{locale}.{issue}"
            );
            pack.render_diagnostic_text(&diagnostic)
                .expect("render without missing arguments")
                .expect("template");
            checked += 1;
        }
    }
    assert_eq!(checked, 72);
    println!("type issue rows rendered: {checked} (9 issues x 8 packs)");
}

#[test]
fn param_int_locale_surfaces_and_arity_diagnostics() {
    for (locale, signed, unsigned) in [
        ("en", "signed", "unsigned"),
        ("la", "signatus", "insignatus"),
        ("ar", "بإشارة", "بلا_إشارة"),
        ("hi", "चिह्नित", "अचिह्नित"),
        ("vi", "có_dấu", "không_dấu"),
        ("th-TH", "มีเครื่องหมาย", "ไม่มีเครื่องหมาย"),
        ("zh-Hans", "有符号", "无符号"),
        ("zh-Hant", "有號", "無號"),
    ] {
        let pack = load_pack(locale);
        for (head, expected_signed) in [(signed, true), (unsigned, false)] {
            let source = format!("functio f({head}[8] value) {{}}");
            // Latin function spelling is used only for Latin; use each pack's keyword.
            let function = &pack.keywords["functio"].canonical;
            let source = source.replacen("functio", function, 1);
            let parsed = parse(lex_with_locale_pack(&source, &pack));
            assert!(parsed.success(), "{locale}: {:?}", parsed.errors);
            let radix_syntax::StmtKind::Func(f) =
                &parsed.program.as_ref().expect("program").statements[0].kind
            else {
                panic!("function")
            };
            assert!(
                matches!(&f.params[0].ty.kind, radix_syntax::TypeExprKind::ParamInt { signed, .. } if *signed == expected_signed),
                "{locale}: {:?}",
                f.params[0].ty.kind
            );
            let source = format!("{function} f({head}[1, 2] value) {{}}");
            let parsed = parse(lex_with_locale_pack(&source, &pack));
            let error = parsed
                .errors
                .iter()
                .find(|e| {
                    e.kind == ParseErrorKind::TypeInvalid
                        && e.args
                            .iter()
                            .any(|a| a.name == "issue" && a.value == "param_int_arity")
                })
                .expect("arity error");
            assert!(
                error
                    .args
                    .iter()
                    .any(|a| a.name == "count" && a.value == "2")
            );
            let diagnostic = Diagnostic::error("PARSE040")
                .with_code("PARSE040")
                .with_args(error.args.clone())
                .with_span(error.span);
            pack.render_diagnostic_text(&diagnostic)
                .expect("render")
                .expect("template");
        }
    }
}

#[test]
fn param_int_fails_closed_in_analysis_until_lowering_exists() {
    for source in [
        "fn f(signed[8] x) {}",
        "fn f(unsigned[8] x) {}",
        "fn f(unsigned x) {}",
        "main { let signed[8] x ← 1 }",
        "type Alias = signed[8]",
    ] {
        let pack = load_pack("en");
        let mut parsed = parse(lex_with_locale_pack(source, &pack));
        assert!(parsed.success(), "parse: {:?}", parsed.errors);
        let mut config = radix_semantic::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(pack);
        let analyzed = radix_semantic::analyze(
            parsed.program.as_ref().expect("program"),
            &config,
            &mut parsed.interner,
        );
        assert!(
            analyzed.diagnostics.iter().any(|d| d.is_error()
                && d.args
                    .iter()
                    .any(|a| a.name == "issue" && a.value == "unknown_type")),
            "{source}: {:?}",
            analyzed.diagnostics
        );
    }
}
