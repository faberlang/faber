use radix_diagnostics::DiagnosticId;

use crate::test_support::analyze_and_get_diagnostics_la;

#[test]
fn output_forms_without_console_contract_lower_to_error_nodes() {
    for keyword in ["nota", "scribe", "mone", "vide"] {
        let source = format!("incipit {{\n {keyword} 1\n {keyword} \"two\"\n}}");
        let fixture = crate::test_support::analyze_source_la_without_console_contract(&source);
        // The output forms have no HIR node of their own: without the hidden console
        // provider the rewrite cannot name `console`, so each form reports an undefined name.
        assert!(fixture.hir.is_none(), "{source}");
        let undefined = fixture
            .result
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UndefinedName))
            .count();
        assert_eq!(undefined, 2, "{source}");
        let warnings: Vec<_> = fixture
            .result
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::IoFormDeprecated))
            .collect();
        assert_eq!(warnings.len(), 2, "{source}");
        assert!(
            warnings.iter().all(|warning| warning
                .args
                .iter()
                .any(|arg| arg.name == "replacement" && arg.value.starts_with("console."))),
            "{source}"
        );
    }
}
use crate::{SemanticErrorKind, WarningKind};

#[test]
fn line_reads_without_console_contract_lower_to_error_nodes() {
    for separator in [" ", "\n", "\n # comment\n ", " # inline comment\n "] {
        let source = format!(
            "incipit {{ sit _ a ← lege{separator}lineam\n sit _ b ← lege{separator}lineam }}"
        );
        let fixture = crate::test_support::analyze_source_la_without_console_contract(&source);
        // The line read has no HIR node: without the hidden console provider the
        // rewrite cannot name `console`, so each read reports an undefined name.
        assert!(fixture.hir.is_none(), "{source}");
        let undefined = fixture
            .result
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UndefinedName))
            .count();
        assert_eq!(undefined, 2, "{source}");
        let warnings: Vec<_> = fixture
            .result
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::IoFormDeprecated))
            .collect();
        assert_eq!(warnings.len(), 2, "{source}");
        for warning in warnings {
            assert!(
                warning
                    .args
                    .iter()
                    .any(|arg| arg.name == "replacement" && arg.value == "console.read_line()")
            );
        }
    }
}

#[test]
fn bare_read_lowers_to_the_whole_input_node() {
    let fixture = crate::test_support::analyze_ok_la("incipit { sit _ all ← lege }");
    let entry = fixture.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let radix_hir::HirStatementKind::Local(local) = &entry.statements[0].kind else {
        panic!("expected local");
    };
    assert!(matches!(
        local.init.as_ref().map(|expr| &expr.kind),
        Some(radix_hir::HirExpressionKind::ReadLine)
    ));
}

#[test]
fn shadowed_read_heads_lower_to_bindings() {
    for name in ["lege", "lineam"] {
        let source = format!("incipit {{ sit textus {name} ← \"data\"\n sit _ x ← {name} }}");
        let fixture = crate::test_support::analyze_ok_la(&source);
        let entry = fixture.hir.as_ref().unwrap().entry.as_ref().unwrap();
        assert_eq!(entry.statements.len(), 2, "{source}");
        let radix_hir::HirStatementKind::Local(binding) = &entry.statements[0].kind else {
            panic!("binding")
        };
        let radix_hir::HirStatementKind::Local(read) = &entry.statements[1].kind else {
            panic!("local")
        };
        assert!(
            matches!(read.init.as_ref().map(|expr| &expr.kind), Some(radix_hir::HirExpressionKind::Path(id)) if *id == binding.def_id),
            "{source}"
        );
    }
}

#[test]
fn deprecated_io_rewrite_warning_identity_and_replacement() {
    for (statement, replacement, each) in [
        (
            "nota \"literal §\", 42",
            "console.out ⇇ \"§ §\\n\"(…, …)",
            Some("console.out ⇇ \"§\\n\"(…)"),
        ),
        (
            "mone 1, 2",
            "console.err ⇇ \"§ §\\n\"(…, …)",
            Some("console.err ⇇ \"§\\n\"(…)"),
        ),
        (
            "nota 1, 2",
            "console.out ⇇ \"§ §\\n\"(…, …)",
            Some("console.out ⇇ \"§\\n\"(…)"),
        ),
        (
            "nota \"hello\"",
            "console.out ⇇ \"§\\n\"(…)",
            Some("console.out ⇇ \"§\\n\"(…)"),
        ),
        (
            "scribe \"hello\"",
            "console.out ⇇ \"§\"(…)",
            Some("console.out ⇇ \"§\"(…)"),
        ),
        (
            "mone \"hello\"",
            "console.err ⇇ \"§\\n\"(…)",
            Some("console.err ⇇ \"§\\n\"(…)"),
        ),
        (
            "vide 1, 2",
            "console.err ⇇ \"§ §\\n\"(…, …)",
            Some("console.err ⇇ \"§\\n\"(…)"),
        ),
        (
            "nota 1, 2, 3",
            "console.out ⇇ \"§ § §\\n\"(…, …, …)",
            Some("console.out ⇇ \"§\\n\"(…)"),
        ),
        (
            "scribe 1, 2",
            "console.out ⇇ \"§ §\"(…, …)",
            Some("console.out ⇇ \"§\"(…)"),
        ),
        (
            "scribe 1",
            "console.out ⇇ \"§\"(…)",
            Some("console.out ⇇ \"§\"(…)"),
        ),
        (
            "mone 1",
            "console.err ⇇ \"§\\n\"(…)",
            Some("console.err ⇇ \"§\\n\"(…)"),
        ),
        (
            "vide 1",
            "console.err ⇇ \"§\\n\"(…)",
            Some("console.err ⇇ \"§\\n\"(…)"),
        ),
        (
            "sit _ x ← lege lineam",
            "console.read_line()",
            Some("console.read_line()"),
        ),
    ] {
        let source = format!("incipit {{ {statement} }}");
        // The hidden console stand-in lets every rewritten form name `console`.
        let fixture = crate::test_support::analyze_source_with_console_la(&source);
        let diagnostics = &fixture.result.diagnostics;
        let errors: Vec<_> = diagnostics.iter().filter(|d| d.is_error()).collect();
        assert!(errors.is_empty(), "{source}: {diagnostics:?}");
        let warnings: Vec<_> = diagnostics
            .iter()
            .filter(|d| {
                (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::IoFormDeprecated)
            })
            .collect();
        assert_eq!(warnings.len(), 1, "{source}: {diagnostics:?}");
        assert_eq!(
            warnings[0].kind,
            SemanticErrorKind::Warning(WarningKind::IoFormDeprecated)
        );
        assert_eq!(
            crate::catalog_semantic::semantic_spec(warnings[0].kind).code,
            "WARN041"
        );
        assert_eq!(
            warnings[0]
                .args
                .iter()
                .find(|a| a.name == "replacement")
                .map(|a| a.value.as_str()),
            Some(replacement),
            "{source}: {:?}",
            warnings[0].args
        );
        // Output statements carry the one-write-per-argument form as well.
        assert_eq!(
            warnings[0]
                .args
                .iter()
                .filter(|a| a.name == "each")
                .map(|a| a.value.as_str())
                .collect::<Vec<_>>(),
            each.into_iter().collect::<Vec<_>>(),
            "{source}: {:?}",
            warnings[0].args
        );
    }
}

/// The keyword's grouping is decided in MIR. Keep both forms in the guidance:
/// the per-argument form is a single-slot write with the same newline policy.
#[test]
fn deprecated_io_rewrite_multi_argument_output_keeps_per_argument_form() {
    for (statement, grouped, each) in [
        (
            "nota 1, 2",
            "console.out ⇇ \"§ §\\n\"(…, …)",
            "console.out ⇇ \"§\\n\"(…)",
        ),
        (
            "scribe 1, 2",
            "console.out ⇇ \"§ §\"(…, …)",
            "console.out ⇇ \"§\"(…)",
        ),
        (
            "mone 1, 2",
            "console.err ⇇ \"§ §\\n\"(…, …)",
            "console.err ⇇ \"§\\n\"(…)",
        ),
        (
            "vide 1, 2, 3",
            "console.err ⇇ \"§ § §\\n\"(…, …, …)",
            "console.err ⇇ \"§\\n\"(…)",
        ),
    ] {
        let source = format!("incipit {{ {statement} }}");
        // The hidden console stand-in lets every rewritten form name `console`.
        let fixture = crate::test_support::analyze_source_with_console_la(&source);
        let diagnostics = &fixture.result.diagnostics;
        let errors: Vec<_> = diagnostics.iter().filter(|d| d.is_error()).collect();
        assert!(errors.is_empty(), "{source}: {diagnostics:?}");
        let [warning] = diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::IoFormDeprecated))
            .collect::<Vec<_>>()[..]
        else {
            panic!("{source}: {diagnostics:?}")
        };
        let arg = |name: &str| {
            warning
                .args
                .iter()
                .find(|a| a.name == name)
                .map(|a| a.value.as_str())
        };
        assert_eq!(
            arg("replacement"),
            Some(grouped),
            "{source}: {:?}",
            warning.args
        );
        assert_eq!(arg("each"), Some(each), "{source}: {:?}", warning.args);
        assert_ne!(grouped, each, "{source}: the two forms must differ");
        // Collapsing the slot list to one slot yields exactly the per-argument write.
        let (head, rest) = grouped.split_once(" ⇇ \"").unwrap();
        let (template, _) = rest.split_once("\"(").unwrap();
        let trailing = template.trim_start_matches("§ ").trim_start_matches('§');
        let expected = format!("{head} ⇇ \"§{trailing}\"(…)");
        assert_eq!(each, expected, "{source}: {each:?} vs {expected:?}");
        assert!(!trailing.contains(' '), "{source}: {each}");
    }
}

#[test]
fn whole_input_and_shadowed_read_do_not_warn() {
    for source in [
        "incipit { sit _ x ← lege }",
        "incipit { sit textus lege ← \"data\"\n sit _ x ← lege }",
    ] {
        let diagnostics = analyze_and_get_diagnostics_la(source);
        assert!(
            !diagnostics.iter().any(|d| d.is_error()),
            "{source}: {diagnostics:?}"
        );
        assert!(
            !diagnostics
                .iter()
                .any(|d| (d).diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::IoFormDeprecated)),
            "{source}: {diagnostics:?}"
        );
    }
}

#[test]
fn repeated_io_forms_each_report_their_own_replacement() {
    let source =
        "incipit { nota 1\n scribe 2\n mone 3\n vide 4\n sit _ x ← lege lineam\n sit _ y ← lege }";
    let diagnostics = analyze_and_get_diagnostics_la(source);
    // A local `console` binding hides the rewrite target: the line read reports
    // an undefined name, and the warning still names the replacement.
    assert!(
        diagnostics
            .iter()
            .filter(|d| d.is_error())
            .all(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UndefinedName)),
        "{diagnostics:?}"
    );
    let replacements: Vec<_> = diagnostics
        .iter()
        .filter(|d| (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::IoFormDeprecated))
        .map(|d| {
            assert_eq!(
                crate::catalog_semantic::semantic_spec(d.kind).code,
                "WARN041"
            );
            d.args
                .iter()
                .find(|a| a.name == "replacement")
                .unwrap()
                .value
                .as_str()
        })
        .collect();
    assert_eq!(
        replacements,
        [
            "console.out ⇇ \"§\\n\"(…)",
            "console.out ⇇ \"§\"(…)",
            "console.err ⇇ \"§\\n\"(…)",
            "console.err ⇇ \"§\\n\"(…)",
            "console.read_line()"
        ]
    );
}

#[test]
fn authored_console_without_import_is_rejected() {
    let diagnostics = analyze_and_get_diagnostics_la("incipit { console.read_line() }");
    assert!(
        diagnostics
            .iter()
            .any(|d| d.kind == SemanticErrorKind::VariableUndefined
                && (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownIdentifier)),
        "{diagnostics:?}"
    );
}

#[test]
fn authored_console_members_without_import_are_rejected() {
    for expression in ["console.out", "console.err", "console.read_line()"] {
        let source = format!("incipit {{ {expression} }}");
        let diagnostics = analyze_and_get_diagnostics_la(&source);
        assert!(
            diagnostics
                .iter()
                .any(|d| d.kind == SemanticErrorKind::VariableUndefined
                    && (d).diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::UnknownIdentifier)),
            "{source}: {diagnostics:?}"
        );
    }
}

#[test]
fn io_form_deprecated_replacements_in_each_locale() {
    use crate::PassConfig;
    use crate::locale::LocalePack;
    use crate::test_support::analyze_source_with_config;

    for (locale, entry, print, write, warn, debug, let_kw, read, line) in [
        (
            "en", "main", "print", "write", "warn", "debug", "let", "read", "line",
        ),
        (
            "la", "incipit", "nota", "scribe", "mone", "vide", "sit", "lege", "lineam",
        ),
        (
            "zh-Hans", "入口", "显示", "写入", "警告", "查看", "设", "读取", "行",
        ),
        (
            "zh-Hant", "入口", "註記", "寫出", "警告", "檢視", "設為", "讀取", "行",
        ),
        (
            "vi",
            "bắt_đầu",
            "ghi_chú",
            "viết",
            "cảnh_báo",
            "xem",
            "đặt",
            "đọc",
            "dòng",
        ),
        (
            "ar",
            "بداية",
            "اعرض",
            "اكتب",
            "نبه",
            "شاهد",
            "ليكن",
            "اقرأ",
            "سطرا",
        ),
        (
            "hi",
            "आरंभ",
            "दिखाओ",
            "लिखो",
            "चेताओ",
            "देखो",
            "बैठा",
            "पढ़ो",
            "पंक्ति",
        ),
        (
            "th-TH",
            "เริ่ม",
            "บันทึก",
            "เขียน",
            "เตือน",
            "ดู",
            "กำหนด",
            "อ่าน",
            "บรรทัด",
        ),
        (
            "de", "start", "drucke", "schreibe", "warne", "diagnose", "sei", "lies", "zeile",
        ),
        (
            "es", "inicio", "imprimir", "escribir", "advertir", "depurar", "sea", "leer", "línea",
        ),
        (
            "fr",
            "principal",
            "afficher",
            "écrire",
            "avertir",
            "déboguer",
            "soit",
            "lire",
            "ligne",
        ),
        (
            "pt-BR",
            "principal",
            "imprima",
            "escreva",
            "alerte",
            "depure",
            "seja",
            "leia",
            "linha",
        ),
        (
            "ru",
            "начало",
            "печатай",
            "пиши",
            "предупреди",
            "отладь",
            "пусть",
            "читай",
            "строка",
        ),
    ] {
        let mut config = PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
                .expect("load locale pack"),
        );
        let source = format!(
            "{entry} {{ {print} 1, 2\n {write} 3\n {warn} 4\n {debug} 5\n {let_kw} _ x ← {read} {line} }}"
        );
        config.file_interfaces.insert(
            crate::deprecated_io::CONSOLE.to_owned(),
            crate::test_support::console_stand_in(),
        );
        let fixture = analyze_source_with_config(&source, config);
        // The hidden console stand-in lets every rewritten form name `console`:
        // the four output statements and the line read lower and warn without an error.
        assert!(
            fixture.result.diagnostics.iter().all(|d| !d.is_error()),
            "{locale}: {:?}",
            fixture.result.diagnostics
        );
        let warnings: Vec<_> = fixture
            .result
            .diagnostics
            .iter()
            .filter(|d| {
                (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::IoFormDeprecated)
            })
            .collect();
        assert_eq!(warnings.len(), 5, "{locale}");
        for (warning, expected) in warnings.iter().zip([
            "console.out ⇇ \"§ §\\n\"(…, …)",
            "console.out ⇇ \"§\"(…)",
            "console.err ⇇ \"§\\n\"(…)",
            "console.err ⇇ \"§\\n\"(…)",
            "console.read_line()",
        ]) {
            assert_eq!(
                crate::catalog_semantic::semantic_spec(warning.kind).code,
                "WARN041"
            );
            assert!(
                warning
                    .args
                    .iter()
                    .any(|arg| arg.name == "replacement" && arg.value == expected)
            );
        }
    }
}

#[test]
fn io_form_deprecated_warning_with_local_console_binding() {
    let diagnostics = analyze_and_get_diagnostics_la(
        "incipit { sit signatus console ← 7\n nota console\n sit _ x ← lege lineam }",
    );
    // A local `console` binding hides the rewrite target: the line read reports
    // an undefined name, and the warning still names the replacement.
    assert!(
        diagnostics
            .iter()
            .filter(|d| d.is_error())
            .all(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UndefinedName)),
        "{diagnostics:?}"
    );
    let replacements: Vec<_> = diagnostics
        .iter()
        .filter(|d| (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::IoFormDeprecated))
        .map(|d| {
            d.args
                .iter()
                .find(|arg| arg.name == "replacement")
                .unwrap()
                .value
                .as_str()
        })
        .collect();
    assert_eq!(
        replacements,
        ["console.out ⇇ \"§\\n\"(…)", "console.read_line()"]
    );
}

#[test]
fn io_form_deprecated_output_span_survives_argument_lowering() {
    use radix_hir::{HirExpressionKind, HirStatementKind};

    let source = "incipit { nota 1 + 2, 3\n scribe 5\n mone 4\n vide 6 }";
    let unit = crate::test_support::analyze_source_with_console_la(source);
    assert!(unit.is_ok(), "{:?}", unit.diagnostics);
    let entry = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    assert_eq!(entry.statements.len(), 4);
    for (statement, (expected, channel, arguments)) in entry.statements.iter().zip([
        ("nota 1 + 2, 3", "out", vec!["1 + 2", "3"]),
        ("scribe 5", "out", vec!["5"]),
        ("mone 4", "err", vec!["4"]),
        ("vide 6", "err", vec!["6"]),
    ]) {
        let HirStatementKind::Expr(expr) = &statement.kind else {
            panic!("expected output expression");
        };
        let HirExpressionKind::SinkInto { sink, item } = &expr.kind else {
            panic!("expected a sink write, got {:?}", expr.kind);
        };
        let HirExpressionKind::Field(receiver, member) = &sink.kind else {
            panic!("expected a field sink, got {:?}", sink.kind);
        };
        assert!(matches!(receiver.kind, HirExpressionKind::Path(_)));
        assert_eq!(unit.interner.resolve(*member), channel);
        let HirExpressionKind::FormatCall(_, args) = &item.kind else {
            panic!("expected a format call, got {:?}", item.kind);
        };
        assert_eq!(expr.span, statement.span);
        assert_eq!(
            &source[expr.span.start as usize..expr.span.end as usize],
            expected
        );
        let actual: Vec<_> = args
            .iter()
            .map(|arg| &source[arg.span.start as usize..arg.span.end as usize])
            .collect();
        assert_eq!(actual, arguments);
    }
}

#[test]
fn io_form_deprecated_literal_and_multiple_arguments_keep_order() {
    use radix_hir::{HirExpressionKind, HirStatementKind};

    let source = "incipit { nota \"literal §\", 1 + 2, 3, 4 }";
    let unit = crate::test_support::analyze_source_with_console_la(source);
    assert!(unit.is_ok(), "{:?}", unit.diagnostics);
    let entry = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Expr(expr) = &entry.statements[0].kind else {
        panic!("expected output expression");
    };
    let HirExpressionKind::SinkInto { item, .. } = &expr.kind else {
        panic!("expected a sink write, got {:?}", expr.kind);
    };
    let HirExpressionKind::FormatCall(_, args) = &item.kind else {
        panic!("expected a format call, got {:?}", item.kind);
    };
    let actual: Vec<_> = args
        .iter()
        .map(|arg| &source[arg.span.start as usize..arg.span.end as usize])
        .collect();
    assert_eq!(actual, ["\"literal §\"", "1 + 2", "3", "4"]);
}

#[test]
fn deprecated_io_rewrite_discovery_uses_parser_claims_and_resolution() {
    use crate::deprecated_io::required;
    for (source, expected) in [
        ("incipit { nota 42 }", true),
        ("incipit { sit _ line ← lege lineam }", true),
        ("incipit { sit _ all ← lege }", false),
        (
            "incipit { sit textus lineam ← \"local\"\n sit _ x ← lineam }",
            false,
        ),
    ] {
        let parsed = radix_parser::parse(radix_lexer::lex(source));
        assert!(parsed.success(), "{source}: {:?}", parsed.errors);
        assert_eq!(
            required(parsed.program.as_ref().unwrap(), &parsed.interner).is_some(),
            expected,
            "{source}"
        );
    }
}

#[test]
fn output_forms_lower_to_console_sinks_under_the_console_stand_in() {
    use radix_hir::{HirExpressionKind, HirStatementKind};
    for (stmt, channel, template) in [
        ("nota 1, 2", "out", "§ §\n"),
        ("scribe 1", "out", "§"),
        ("mone 1", "err", "§\n"),
        ("vide 1", "err", "§\n"),
    ] {
        let source = format!("incipit {{ {stmt} }}");
        let fixture = crate::test_support::analyze_source_with_console_la(&source);
        assert!(fixture.is_ok(), "{source}: {:?}", fixture.diagnostics);
        assert!(
            fixture
                .diagnostics
                .iter()
                .any(|diag| diag.diagnostic_id == Some(DiagnosticId::IoFormDeprecated)),
            "{source}: no deprecation warning"
        );
        let entry = fixture.hir.as_ref().unwrap().entry.as_ref().unwrap();
        let HirStatementKind::Expr(expr) = &entry.statements[0].kind else {
            panic!("{source}: expected expression statement")
        };
        let HirExpressionKind::SinkInto { sink, item } = &expr.kind else {
            panic!("{source}: expected a sink write, got {:?}", expr.kind)
        };
        let HirExpressionKind::Field(receiver, member) = &sink.kind else {
            panic!("{source}: expected a field sink, got {:?}", sink.kind)
        };
        assert_eq!(fixture.interner.resolve(*member), channel, "{source}");
        assert!(
            matches!(receiver.kind, HirExpressionKind::Path(_)),
            "{source}: expected a path receiver"
        );
        let HirExpressionKind::FormatCall(slot, args) = &item.kind else {
            panic!("{source}: expected a format call, got {:?}", item.kind)
        };
        assert_eq!(fixture.interner.resolve(*slot), template, "{source}");
        let expected = if stmt.starts_with("nota") { 2 } else { 1 };
        assert_eq!(args.len(), expected, "{source}");
        // With several arguments each one is formatted on its own in the caller's file.
        if expected > 1 {
            assert!(
                args.iter().all(|arg| matches!(
                    &arg.kind,
                    HirExpressionKind::FormatCall(slot, _) if fixture.interner.resolve(*slot) == "§"
                )),
                "{source}"
            );
        }
    }
    // The stand-in is the hidden provider only: `console` stays out of the fixture's scope.
    let fixture =
        crate::test_support::analyze_source_with_console_la("incipit { console.out \"hi\" }");
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::UndefinedName)),
        "{:?}",
        fixture.diagnostics
    );
}
