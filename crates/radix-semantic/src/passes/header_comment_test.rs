use crate::locale::LocalePack;
use crate::test_support::{analyze_source_la, analyze_source_with_config, has_arg};
use crate::{PassConfig, SemanticError, SemanticErrorKind, WarningKind};
use radix_diagnostics::{DiagnosticGroups, DiagnosticId};

fn la_config() -> PassConfig {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .expect("load Latin locale pack"),
    );
    config
}

fn header_warnings(diagnostics: &[SemanticError]) -> Vec<&SemanticError> {
    diagnostics
        .iter()
        .filter(|diag| {
            matches!(
                diag.diagnostic_id,
                Some(DiagnosticId::LargeHeaderComment | DiagnosticId::LicenseComment)
            )
        })
        .collect()
}

fn comment_block(lines: usize, prefix: &str) -> String {
    (1..=lines)
        .map(|i| format!("# {prefix} {i}"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn header_at_default_budget_is_clean() {
    let source = format!(
        "{}\nfunctio f() → signatus {{\n    redde 1\n}}\n",
        comment_block(10, "line")
    );
    let result = analyze_source_la(&source);
    assert!(
        header_warnings(&result.diagnostics).is_empty(),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn header_above_default_budget_warns_with_first_line_span_and_args() {
    let first_line = "# line 1";
    let source = format!(
        "{}\nfunctio f() → signatus {{\n    redde 1\n}}\n",
        comment_block(11, "line")
    );
    let result = analyze_source_la(&source);
    let found = header_warnings(&result.diagnostics);
    assert_eq!(found.len(), 1, "{:?}", result.diagnostics);
    let diag = found[0];
    assert_eq!(diag.diagnostic_id, Some(DiagnosticId::LargeHeaderComment));
    assert_eq!(
        diag.kind,
        SemanticErrorKind::Warning(WarningKind::LargeHeaderComment)
    );
    assert!(has_arg(diag, "lines", "11"), "{:?}", diag.args);
    assert!(has_arg(diag, "budget", "10"), "{:?}", diag.args);
    assert_eq!(diag.span.start, 0);
    assert_eq!(diag.span.end as usize, first_line.len());
    assert!(
        DiagnosticId::LargeHeaderComment
            .groups()
            .contains(DiagnosticGroups::STYLE)
    );
}

#[test]
fn multi_paragraph_header_counts_comment_lines_without_blank_spacers() {
    let para1 = comment_block(6, "first");
    let para2 = comment_block(5, "second");
    let source = format!("{para1}\n\n{para2}\n\nfunctio f() → signatus {{\n    redde 1\n}}\n");
    let result = analyze_source_la(&source);
    let found = header_warnings(&result.diagnostics);
    assert_eq!(found.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(
        found[0].diagnostic_id,
        Some(DiagnosticId::LargeHeaderComment)
    );
    assert!(has_arg(found[0], "lines", "11"), "{:?}", found[0].args);
    assert!(has_arg(found[0], "budget", "10"), "{:?}", found[0].args);
}

#[test]
fn mid_file_large_comment_does_not_warn() {
    let source = format!(
        "functio a() → signatus {{\n    redde 1\n}}\n\n{}\nfunctio b() → signatus {{\n    redde 2\n}}\n",
        comment_block(15, "mid")
    );
    let result = analyze_source_la(&source);
    assert!(
        header_warnings(&result.diagnostics).is_empty(),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn comment_after_import_does_not_warn() {
    let source = format!(
        "importa ex \"norma:console\" sit {{ print }}\n\n{}\nfunctio f() → signatus {{\n    redde 1\n}}\n",
        comment_block(15, "after import")
    );
    let result = analyze_source_la(&source);
    assert!(
        header_warnings(&result.diagnostics).is_empty(),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn region_leading_comments_count_as_file_header() {
    let source = format!(
        "{}\nregio exemplum\n\nfunctio f() → signatus {{\n    redde 1\n}}\n",
        comment_block(11, "doc")
    );
    let result = analyze_source_la(&source);
    let found = header_warnings(&result.diagnostics);
    assert_eq!(found.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(
        found[0].diagnostic_id,
        Some(DiagnosticId::LargeHeaderComment)
    );
    assert!(has_arg(found[0], "lines", "11"), "{:?}", found[0].args);
}

#[test]
fn comment_only_file_uses_end_trivia() {
    let source = format!("{}\n", comment_block(12, "only comments"));
    let result = analyze_source_la(&source);
    let found = header_warnings(&result.diagnostics);
    assert_eq!(found.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(
        found[0].diagnostic_id,
        Some(DiagnosticId::LargeHeaderComment)
    );
    assert!(has_arg(found[0], "lines", "12"), "{:?}", found[0].args);
}

#[test]
fn custom_header_budget_raises_or_disables_w0070() {
    let source = format!(
        "{}\nfunctio f() → signatus {{\n    redde 1\n}}\n",
        comment_block(15, "line")
    );
    let mut raised = la_config();
    raised.header_comment_budget = Some(20);
    assert!(header_warnings(&analyze_source_with_config(&source, raised).diagnostics).is_empty());

    let mut disabled = la_config();
    disabled.header_comment_budget = Some(0);
    assert!(header_warnings(&analyze_source_with_config(&source, disabled).diagnostics).is_empty());
}

#[test]
fn spdx_one_line_comment_warns_w0071() {
    let first_line = "# SPDX-License-Identifier: MIT";
    let source = format!("{first_line}\nfunctio f() → signatus {{\n    redde 1\n}}\n");
    let result = analyze_source_la(&source);
    let found = header_warnings(&result.diagnostics);
    assert_eq!(found.len(), 1, "{:?}", result.diagnostics);
    let diag = found[0];
    assert_eq!(diag.diagnostic_id, Some(DiagnosticId::LicenseComment));
    assert_eq!(
        diag.kind,
        SemanticErrorKind::Warning(WarningKind::LicenseComment)
    );
    assert_eq!(diag.span.start, 0);
    assert_eq!(diag.span.end as usize, first_line.len());
    assert!(DiagnosticId::LicenseComment.groups().is_empty());
}

#[test]
fn long_license_header_emits_w0071_and_suppresses_w0070() {
    let source = "\
# Copyright 2026 Example Corp
# All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files, to deal in the Software
# without restriction, including without limitation the rights to use, copy,
# modify, merge, publish, distribute, sublicense, and/or sell copies of the
# Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The software is provided \"as is\", without warranty of any kind.
functio f() → signatus {
    redde 1
}
";
    let result = analyze_source_la(source);
    let found = header_warnings(&result.diagnostics);
    assert_eq!(found.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(found[0].diagnostic_id, Some(DiagnosticId::LicenseComment));
}

#[test]
fn wrapped_license_boilerplate_and_copyright_combinations_detect() {
    let cases = [
        "# Permission is hereby\n# granted, free of charge.\n",
        "# Licensed under the Apache\n# License, Version 2.0.\n",
        "# Redistribution and use in source\n# and binary forms, with or without.\n",
        "# © 2026 Example. Distributed under BSD.\n",
        "# Copyright 2026 Example — Apache-2.0\n",
        "# Copyright 2026 Example (MIT License)\n",
        "# Copyright 2026 Example\n# All rights reserved.\n",
    ];
    for header in cases {
        let source = format!("{header}functio f() → signatus {{\n    redde 1\n}}\n");
        let result = analyze_source_la(&source);
        let found = header_warnings(&result.diagnostics);
        assert_eq!(
            found.len(),
            1,
            "expected W0071 for header:\n{header}\ngot: {:?}",
            result.diagnostics
        );
        assert_eq!(found[0].diagnostic_id, Some(DiagnosticId::LicenseComment));
    }
}

#[test]
fn ordinary_comments_mentioning_license_or_template_do_not_warn_w0071() {
    let cases = [
        "# validate license key before accepting the request\n",
        "# Copyright notice formatting helper for templates\n",
        "# check whether the user holds a valid license\n",
    ];
    for header in cases {
        let source = format!("{header}functio f() → signatus {{\n    redde 1\n}}\n");
        let result = analyze_source_la(&source);
        assert!(
            header_warnings(&result.diagnostics).is_empty(),
            "unexpected warning for header:\n{header}\ngot: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn w0071_still_warns_when_w0070_budget_is_zero() {
    let source =
        "# SPDX-License-Identifier: Apache-2.0\nfunctio f() → signatus {\n    redde 1\n}\n";
    let mut config = la_config();
    config.header_comment_budget = Some(0);
    let result = analyze_source_with_config(source, config);
    let found = header_warnings(&result.diagnostics);
    assert_eq!(found.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(found[0].diagnostic_id, Some(DiagnosticId::LicenseComment));
}

#[test]
fn test_section_flag_suppresses_w0070_and_w0071() {
    let large = format!(
        "{}\nfunctio f() → signatus {{\n    redde 1\n}}\n",
        comment_block(12, "test doc")
    );
    let mut config = la_config();
    config.is_test_section = true;
    assert!(header_warnings(&analyze_source_with_config(&large, config).diagnostics).is_empty());

    let license = "# SPDX-License-Identifier: MIT\nfunctio f() → signatus {\n    redde 1\n}\n";
    let mut config = la_config();
    config.is_test_section = true;
    assert!(header_warnings(&analyze_source_with_config(license, config).diagnostics).is_empty());
}
