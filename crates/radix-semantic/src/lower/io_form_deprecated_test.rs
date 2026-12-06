use crate::test_support::analyze_and_get_diagnostics_la;
use crate::{SemanticErrorKind, WarningKind};

#[test]
fn read_initializers_lower_as_one_line_read_each() {
    for separator in [" ", "\n", "\n # comment\n ", " # inline comment\n "] {
        let source = format!(
            "incipit {{ sit _ a ← lege{separator}lineam\n sit _ b ← lege{separator}lineam }}"
        );
        let fixture = crate::test_support::analyze_ok_la(&source);
        let entry = fixture.hir.as_ref().unwrap().entry.as_ref().unwrap();
        assert_eq!(entry.statements.len(), 2, "{source}");
        for stmt in &entry.statements {
            let radix_hir::HirStatementKind::Local(local) = &stmt.kind else {
                panic!("expected local: {source}");
            };
            assert!(
                matches!(
                    local.init.as_ref().map(|expr| &expr.kind),
                    Some(radix_hir::HirExpressionKind::ReadLine(true))
                ),
                "{source}"
            );
        }
    }
}

#[test]
fn bare_and_standalone_read_initializers_lower_distinctly() {
    let fixture =
        crate::test_support::analyze_ok_la("incipit { sit _ all ← lege\n sit _ line ← lineam }");
    let entry = fixture.hir.as_ref().unwrap().entry.as_ref().unwrap();
    assert_eq!(entry.statements.len(), 2);
    for (stmt, expected) in entry.statements.iter().zip([false, true]) {
        let radix_hir::HirStatementKind::Local(local) = &stmt.kind else {
            panic!("expected local");
        };
        assert!(
            matches!(local.init.as_ref().map(|expr| &expr.kind), Some(radix_hir::HirExpressionKind::ReadLine(is_line)) if *is_line == expected)
        );
    }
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
fn io_form_deprecated_warning_identity_and_replacement() {
    for (statement, replacement) in [
        ("nota 1, 2", "console.print(\"§ §\"(…, …))"),
        ("nota \"hello\"", "console.print(…)"),
        ("scribe \"hello\"", "console.out ⇇ …"),
        ("mone \"hello\"", "console.warn_line(…)"),
        ("vide 1, 2", "console.warn_line(\"§ §\"(…, …))"),
        ("nota 1, 2, 3", "console.print(\"§ § §\"(…, …, …))"),
        ("scribe 1, 2", "console.out ⇇ \"§ §\"(…, …)"),
        ("scribe 1", "console.out ⇇ \"§\"(…)"),
        ("mone 1", "console.warn_line(\"§\"(…))"),
        ("vide 1", "console.warn_line(\"§\"(…))"),
        ("sit _ x ← lege lineam", "console.read_line()"),
    ] {
        let source = format!("incipit {{ {statement} }}");
        let diagnostics = analyze_and_get_diagnostics_la(&source);
        assert!(
            !diagnostics.iter().any(|d| d.is_error()),
            "{source}: {diagnostics:?}"
        );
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
        assert!(
            warnings[0]
                .args
                .iter()
                .any(|a| a.name == "replacement" && a.value == replacement)
        );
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
    assert!(!diagnostics.iter().any(|d| d.is_error()), "{diagnostics:?}");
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
            "console.print(\"§\"(…))",
            "console.out ⇇ \"§\"(…)",
            "console.warn_line(\"§\"(…))",
            "console.warn_line(\"§\"(…))",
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
    ] {
        let mut config = PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
                .expect("load locale pack"),
        );
        let source = format!(
            "{entry} {{ {print} 1, 2\n {write} 3\n {warn} 4\n {debug} 5\n {let_kw} _ x ← {read} {line} }}"
        );
        let fixture = analyze_source_with_config(&source, config);
        assert!(
            fixture.success(),
            "{locale}: {:?}",
            fixture.result.diagnostics
        );
        let entry_hir = fixture.hir.as_ref().unwrap().entry.as_ref().unwrap();
        assert_eq!(entry_hir.statements.len(), 5, "{locale}");
        let radix_hir::HirStatementKind::Local(local) = &entry_hir.statements[4].kind else {
            panic!("expected localized read initializer: {locale}");
        };
        assert!(
            matches!(
                local.init.as_ref().map(|expr| &expr.kind),
                Some(radix_hir::HirExpressionKind::ReadLine(true))
            ),
            "{locale}"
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
            "console.print(\"§ §\"(…, …))",
            "console.out ⇇ \"§\"(…)",
            "console.warn_line(\"§\"(…))",
            "console.warn_line(\"§\"(…))",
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
        "incipit { sit numerus console ← 7\n nota console\n sit _ x ← lege lineam }",
    );
    assert!(!diagnostics.iter().any(|d| d.is_error()), "{diagnostics:?}");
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
        ["console.print(\"§\"(…))", "console.read_line()"]
    );
}

#[test]
fn io_form_deprecated_output_span_survives_argument_lowering() {
    use radix_hir::{HirExpressionKind, HirStatementKind};

    let source = "incipit { nota 1 + 2, 3\n scribe 5\n mone 4\n vide 6 }";
    let unit = crate::test_support::analyze_ok_la(source);
    let entry = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    assert_eq!(entry.statements.len(), 4);
    for (statement, (expected, arguments)) in entry.statements.iter().zip([
        ("nota 1 + 2, 3", vec!["1 + 2", "3"]),
        ("scribe 5", vec!["5"]),
        ("mone 4", vec!["4"]),
        ("vide 6", vec!["6"]),
    ]) {
        let HirStatementKind::Expr(expr) = &statement.kind else {
            panic!("expected output expression");
        };
        let HirExpressionKind::Output(_, args) = &expr.kind else {
            panic!("expected output");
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
    let unit = crate::test_support::analyze_ok_la(source);
    let entry = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Expr(expr) = &entry.statements[0].kind else {
        panic!("expected output expression");
    };
    let HirExpressionKind::Output(_, args) = &expr.kind else {
        panic!("expected output");
    };
    let actual: Vec<_> = args
        .iter()
        .map(|arg| &source[arg.span.start as usize..arg.span.end as usize])
        .collect();
    assert_eq!(actual, ["\"literal §\"", "1 + 2", "3", "4"]);
}
