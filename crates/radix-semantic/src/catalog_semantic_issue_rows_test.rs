//! Completeness gate: every issue slug the semantic passes emit has an `en`
//! reader-pack message row.
//!
//! The reader pack looks a row up by `(code, issue)`. A slug with no row falls
//! back to the code's base text with a `[locale pack missing row: ...]` suffix,
//! so `faber check --diagnostics` loses the specific message. The gate scans the
//! production sources of this crate for slug literals in the emission shapes the
//! passes use and fails with the slugs that no `en` row names.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::SemanticErrorKind;
use radix_diagnostics::{DIAGNOSTIC_CODES, DiagnosticArg, DiagnosticId};

const EN_PACK: &str = "../../locale/en/pack.toml";

/// The air-purity pass's `reject(span, issue)` definition. Other passes define
/// a method of the same name with another signature (`insere_fold`'s takes the
/// issue first, `air_unroll`'s takes only a cause), so the call shape is read
/// only from a source that defines this one.
const AIR_PURITY_REJECT_SIGNATURE: &str = "fn reject(&mut self, span: Span, issue: &'static str)";

fn production_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read src dir") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            production_sources(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs")
            && !path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with("_test.rs") || name.ends_with("_tests.rs"))
        {
            out.push(path);
        }
    }
}

/// The quoted slug starting at the first `"` of `text`, when it is a plain
/// lowercase identifier.
fn leading_slug(text: &str) -> Option<&str> {
    let body = text.trim_start().strip_prefix('"')?;
    let slug = &body[..body.find('"')?];
    (!slug.is_empty()
        && slug
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'))
    .then_some(slug)
}

/// The slug of a `reject_with_arg(span, "slug", ...)` or `reject(span, "slug")`
/// call, given the text after its opening paren: the first string literal after
/// the span argument, which may sit on a later line.
fn reject_with_arg_slug(call_rest: &str) -> Option<&str> {
    let mut depth = 0usize;
    for (at, ch) in call_rest.char_indices() {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.checked_sub(1)?,
            ',' if depth == 0 => return leading_slug(&call_rest[at + 1..]),
            _ => {}
        }
    }
    None
}

/// The first top-level argument of a call, given the text after its opening paren.
/// Nested calls, vectors, and blocks are skipped while finding the outer comma.
fn first_call_argument(call_rest: &str) -> Option<&str> {
    let mut depth = 0usize;
    for (at, ch) in call_rest.char_indices() {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' if depth == 0 => return None,
            ')' | ']' | '}' => depth = depth.checked_sub(1)?,
            ',' if depth == 0 => return Some(&call_rest[..at]),
            _ => {}
        }
    }
    None
}

/// Slugs from `error_with_args_at(vec![issue("slug"), ...], span)` calls.
fn error_with_args_at_issue_slugs(source: &str, slugs: &mut BTreeSet<String>) {
    for (at, _) in source.match_indices("error_with_args_at(") {
        let rest = &source[at + "error_with_args_at(".len()..];
        let Some(args) = first_call_argument(rest) else {
            continue;
        };
        for (issue_at, _) in args.match_indices("issue(") {
            if let Some(slug) = leading_slug(&args[issue_at + "issue(".len()..]) {
                slugs.insert(slug.to_owned());
            }
        }
    }
}

fn emitted_issue_slugs(source: &str) -> BTreeSet<String> {
    let mut slugs = BTreeSet::new();
    let lines: Vec<&str> = source.lines().collect();
    for (index, line) in lines.iter().enumerate() {
        // `const ISSUE_X: &str = "slug";` (value may sit on the next line).
        if let Some(rest) = line.split("const ISSUE_").nth(1)
            && let Some(value) = rest.split(": &str =").nth(1)
        {
            let value = if value.trim().is_empty() {
                lines.get(index + 1).copied().unwrap_or("")
            } else {
                value
            };
            if let Some(slug) = leading_slug(value) {
                slugs.insert(slug.to_owned());
            }
        }
        // `("issue", "slug")` / `.with_arg("issue", "slug")`.
        for (at, _) in line.match_indices("\"issue\",") {
            if let Some(slug) = leading_slug(&line[at + "\"issue\",".len()..]) {
                slugs.insert(slug.to_owned());
            }
        }
        // `undefined_member("slug", span)`.
        for (at, _) in line.match_indices("undefined_member(") {
            if let Some(slug) = leading_slug(&line[at + "undefined_member(".len()..]) {
                slugs.insert(slug.to_owned());
            }
        }
    }
    // `reject_with_arg(span, "slug", "name", value)`; the arguments usually sit
    // on their own lines, so this shape reads the whole source, not one line.
    for (at, _) in source.match_indices("reject_with_arg(") {
        if let Some(slug) = reject_with_arg_slug(&source[at + "reject_with_arg(".len()..]) {
            slugs.insert(slug.to_owned());
        }
    }
    // `self.reject(span, "slug")`, read only where the air-purity `reject` is
    // defined.
    if source.contains(AIR_PURITY_REJECT_SIGNATURE) {
        for (at, _) in source.match_indices(".reject(") {
            if let Some(slug) = reject_with_arg_slug(&source[at + ".reject(".len()..]) {
                slugs.insert(slug.to_owned());
            }
        }
    }
    // `error_with_args_at(vec![issue("slug"), ...], span)`; read the first
    // argument as a whole because the issue helper call is nested in `vec!`.
    error_with_args_at_issue_slugs(source, &mut slugs);
    slugs
}

const LA_PACK: &str = "../../locale/la/pack.toml";

fn pack_flat_codes(rel_path: &str) -> BTreeSet<String> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let text = fs::read_to_string(manifest.join(rel_path)).expect("read pack");
    let pack: toml::Table = text.parse().expect("pack parses");
    let diagnostics = pack
        .get("diagnostics")
        .and_then(toml::Value::as_table)
        .expect("pack has a diagnostics table");
    diagnostics.keys().cloned().collect()
}

fn emitted_diagnostic_ids(source: &str) -> BTreeSet<String> {
    let mut variants = BTreeSet::new();
    let needle = "DiagnosticId::";
    let mut rest = source;
    while let Some(at) = rest.find(needle) {
        let after = &rest[at + needle.len()..];
        let len = after
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        if len > 0 {
            let ident = &after[..len];
            if ident.as_bytes()[0].is_ascii_uppercase() {
                variants.insert(ident.to_owned());
            }
        }
        rest = &after[len..];
    }
    variants
}

#[test]
fn every_emitted_semantic_issue_slug_has_an_en_message_row() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for rel in [
        "src",
        "../radix-semantic-borrow/src",
        "../radix-semantic-core/src",
        "../radix-semantic-kernel/src",
        "../radix-semantic-lower/src",
        "../radix-semantic-typecheck/src",
        "../radix-semantic-passes/src",
    ] {
        production_sources(&manifest.join(rel), &mut files);
    }
    let mut emitted_variants = BTreeSet::new();
    for file in &files {
        let text = fs::read_to_string(file).expect("read source");
        emitted_variants.extend(emitted_diagnostic_ids(&text));
    }
    assert!(
        emitted_variants.len() > 300,
        "diagnostic scan found only {} DiagnosticId variants; the scanner is broken",
        emitted_variants.len()
    );

    let la_rows = pack_flat_codes(LA_PACK);
    let en_rows = pack_flat_codes(EN_PACK);

    let mut variant_to_code: std::collections::BTreeMap<&str, &str> =
        std::collections::BTreeMap::new();
    for entry in DIAGNOSTIC_CODES {
        variant_to_code.insert(entry.id.name(), entry.code);
    }

    let mut missing_la = Vec::new();
    let mut missing_en = Vec::new();
    for variant in &emitted_variants {
        if let Some(&code) = variant_to_code.get(variant.as_str()) {
            if !la_rows.contains(code) {
                missing_la.push(format!("DiagnosticId::{variant} ({code})"));
            }
            if !en_rows.contains(code) {
                missing_en.push(format!("DiagnosticId::{variant} ({code})"));
            }
        }
    }
    assert!(
        missing_la.is_empty(),
        "diagnostics emitted by radix-semantic with no la pack row (locale/la/pack.toml): {missing_la:?}"
    );
    assert!(
        missing_en.is_empty(),
        "diagnostics emitted by radix-semantic with no en pack row (locale/en/pack.toml): {missing_en:?}"
    );
}

#[test]
fn scanner_reads_the_slug_of_one_line_error_with_args_at_issue_helper() {
    let source = r#"self.error_with_args_at(vec![issue("one_line_slug")], span);"#;
    assert_eq!(
        emitted_issue_slugs(source),
        BTreeSet::from(["one_line_slug".to_owned()])
    );
}

#[test]
fn scanner_reads_the_slug_of_split_error_with_args_at_issue_helper() {
    let source = r#"
        self.error_with_args_at(
            vec![
                issue("split_issue_slug"),
                DiagnosticArg::new("detail", "ignored"),
            ],
            span,
        );
    "#;
    assert_eq!(
        emitted_issue_slugs(source),
        BTreeSet::from(["split_issue_slug".to_owned()])
    );
}

#[test]
fn scanner_reads_the_slug_of_a_one_line_reject_with_arg_call() {
    let source = r#"self.reject_with_arg(span, "some_slug", "method", &method);"#;
    assert_eq!(
        emitted_issue_slugs(source),
        BTreeSet::from(["some_slug".to_owned()])
    );
}

#[test]
fn scanner_reads_the_slug_of_a_split_reject_with_arg_call() {
    let source = r#"
        self.reject_with_arg(
            expr.span,
            "split_slug",
            "causa",
            "not_bounded",
        );
    "#;
    assert_eq!(
        emitted_issue_slugs(source),
        BTreeSet::from(["split_slug".to_owned()])
    );
}

#[test]
fn scanner_skips_the_reject_with_arg_definition() {
    let source = r"
    fn reject_with_arg(
        &mut self,
        span: Span,
        issue: &'static str,
        name: &'static str,
        value: impl Into<String>,
    ) {
    }
    ";
    assert!(emitted_issue_slugs(source).is_empty());
}

#[test]
fn scanner_reads_the_slug_of_an_air_purity_reject_call() {
    let source = r#"
    fn reject(&mut self, span: Span, issue: &'static str) {}

    fn check(&mut self) {
        self.reject(span, "plain_slug");
        match region {
            Some(HandlerRegion::Catch) => self.reject(expr.span, "arm_slug"),
            None => self.reject(cape.span, ISSUE_NOT_A_LITERAL),
        }
        self.reject(expr.span, issue);
    }
    "#;
    assert_eq!(
        emitted_issue_slugs(source),
        BTreeSet::from(["plain_slug".to_owned(), "arm_slug".to_owned()])
    );
}

#[test]
fn scanner_skips_a_reject_method_with_another_signature() {
    let source = r#"
    fn reject(&mut self, issue: &'static str, path: Symbol, span: Span) {}

    fn check(&mut self) {
        self.reject("not_a_slug_row", path, span);
        self.reject(name, "also_not_a_slug_row");
    }
    "#;
    assert!(emitted_issue_slugs(source).is_empty());
}

/// The slug scan above covers the `en` row for `tensor_method_receiver`; the
/// catalog arm still needs its own proof: an issue with no catalog-recognized
/// slug leaves the help renderer at its fallthrough and the diagnostic loses
/// its baseline help.
#[test]
fn air_purity_tensor_method_receiver_issue_renders_through_the_catalog() {
    let args = [
        DiagnosticArg::new("issue", "tensor_method_receiver"),
        DiagnosticArg::new("lane", "air"),
        DiagnosticArg::new("method", "gelu"),
    ];
    let help = super::semantic_help(SemanticErrorKind::AirPurityViolation, &args)
        .expect("catalog recognizes the tensor_method_receiver air-purity issue");
    assert_eq!(help, super::AIR_PURITY_HELP);
}

#[test]
fn air_purity_method_issues_require_the_template_argument() {
    for issue in ["method_call", "tensor_method_receiver"] {
        let args = [DiagnosticArg::new("issue", issue)];
        assert!(
            super::semantic_help(SemanticErrorKind::AirPurityViolation, &args).is_none(),
            "{issue} requires its method argument"
        );

        let args = [
            DiagnosticArg::new("issue", issue),
            DiagnosticArg::new("method", "gelu"),
        ];
        assert_eq!(
            super::semantic_help(SemanticErrorKind::AirPurityViolation, &args),
            Some(super::AIR_PURITY_HELP.to_owned()),
            "{issue} renders shared baseline help when its method argument is present"
        );
    }
}

#[test]
fn thread_range_zero_origin_refusal_has_issue_specific_catalog_help() {
    let args = [DiagnosticArg::new(
        "issue",
        "itera_filum_range_requires_zero_origin",
    )];
    assert_eq!(
        super::semantic_help(SemanticErrorKind::LoweringError, &args).as_deref(),
        Some("start the range at literal 0 and omit its step")
    );
}

#[test]
fn range_coord_refusals_have_issue_specific_catalog_help() {
    let zero_origin = [DiagnosticArg::new(
        "issue",
        "itera_apud_range_requires_zero_origin",
    )];
    assert_eq!(
        super::semantic_help(SemanticErrorKind::TypeMismatch, &zero_origin).as_deref(),
        Some("start the range at literal 0 and omit its step, or drop `at`")
    );
    let head_arity = [DiagnosticArg::new(
        "issue",
        "itera_apud_head_arity_mismatch",
    )];
    assert_eq!(
        super::semantic_help(SemanticErrorKind::TypeMismatch, &head_arity).as_deref(),
        Some(
            "give `at` one name for each axis of every clause in the loop head, outer clause first"
        )
    );
}

#[test]
fn type_mismatch_help_respects_first_issue_and_category() {
    let args = [
        DiagnosticArg::new("issue", "itera_apud_range_requires_zero_origin"),
        DiagnosticArg::new("issue", "itera_filum_range_requires_zero_origin"),
    ];
    assert_eq!(
        super::semantic_help(SemanticErrorKind::TypeMismatch, &args).as_deref(),
        Some("start the range at literal 0 and omit its step, or drop `at`")
    );
    assert!(super::semantic_help(SemanticErrorKind::LoweringError, &args).is_none());
    let lowering = [DiagnosticArg::new(
        "issue",
        "itera_filum_range_requires_zero_origin",
    )];
    assert_eq!(
        super::semantic_help(SemanticErrorKind::LoweringError, &lowering).as_deref(),
        Some("start the range at literal 0 and omit its step")
    );
    assert!(super::semantic_help(SemanticErrorKind::TypeMismatch, &lowering).is_none());
}

/// The range-reduction refusal issues need issue-specific catalog help as well as
/// locale rows; otherwise checker emissions have no catalog-recognized identity.
#[test]
fn range_reduction_refusal_issues_render_through_the_catalog() {
    let cases = [
        (
            "reducta_range_source_apud",
            "drop the `at` clause: the binder already holds the range's value at each step",
        ),
        (
            "reducta_range_source_grouped",
            "a range has no buckets; reduce over a tensor to group, or fold the range into one result",
        ),
        (
            "reducta_range_source_filum",
            "drop `thread`: the enclosing lane loop runs in parallel, and each lane folds its range in order",
        ),
        (
            "reducta_range_source_positional",
            "over a range the selected position is the binder's own value; fold it with max, min or count instead",
        ),
        (
            "reducta_range_source_requires_body",
            "bind the range value and return the term: `reduce via … from a ‥ b let k { return … }`",
        ),
    ];
    for (issue, expected) in cases {
        let args = [DiagnosticArg::new("issue", issue)];
        assert_eq!(
            super::semantic_help(SemanticErrorKind::TypeMismatch, &args).as_deref(),
            Some(expected),
            "catalog must recognize SEM010:{issue}"
        );
    }

    let unknown = [DiagnosticArg::new("issue", "unknown_range_reduction_issue")];
    assert!(
        super::semantic_help(SemanticErrorKind::TypeMismatch, &unknown).is_none(),
        "unknown SEM010 issues must not receive guessed catalog help"
    );
}

/// WARN003 explain help must tell users that a conversion reached by `↦` is used.
#[test]
fn unused_function_explain_help_mentions_conversion_usage_by_arrow() {
    let help = super::semantic_spec(SemanticErrorKind::Warning(
        crate::WarningKind::UnusedFunction,
    ))
    .help
    .expect("WARN003 has explain help");
    assert!(
        help.contains("↦") && help.contains("conversion"),
        "WARN003 help should explain that a conversion reached by `↦` counts as used: {help}"
    );
}

/// Catalog help renders as Markdown, so the backticks inside every `Some(help)`
/// must pair. An unclosed one leaks a broken code span into `faber explain`
/// output (SEM059 shipped with exactly one before this gate).
#[test]
fn semantic_spec_help_backticks_are_balanced() {
    for &kind in super::SEMANTIC_ERROR_KINDS {
        let Some(help) = super::semantic_spec(kind).help else {
            continue;
        };
        assert_eq!(
            help.matches('`').count() % 2,
            0,
            "unbalanced backticks in semantic help for {kind:?}: {help:?}"
        );
    }
}

/// The four issues emitted through `reject(span, slug)` / `reject_with_arg`
/// that had no `en` row each need their own catalog arm, for the same reason.
#[test]
fn air_purity_first_reduction_sort_and_recovery_issues_render_through_the_catalog() {
    for issue in [
        "reducta_first_unbounded_source",
        "recovery_type_mismatch",
        "rethrow_in_recovery",
        "sort_expression_unsupported",
    ] {
        let args = [
            DiagnosticArg::new("issue", issue),
            DiagnosticArg::new("lane", "air"),
        ];
        let help = super::semantic_help(SemanticErrorKind::AirPurityViolation, &args)
            .unwrap_or_else(|| panic!("catalog recognizes the {issue} air-purity issue"));
        assert_eq!(help, super::AIR_PURITY_HELP, "{issue}");
    }
}

#[test]
fn explicit_value_marker_and_capture_have_distinct_catalog_help() {
    for issue in [
        "explicit_value_needs_marker",
        "bounded_buffer_named_place",
        "bounded_buffer_capture",
    ] {
        let args = [DiagnosticArg::new("issue", issue)];
        let help = super::semantic_help(SemanticErrorKind::BoundedBufferCapture, &args).unwrap();
        for marker in ["copy", "own", "ref"] {
            assert_eq!(
                help.contains(marker),
                issue != "bounded_buffer_capture",
                "{issue}: {help}"
            );
        }
        assert_eq!(
            help.contains("closure parameter"),
            issue == "bounded_buffer_capture"
        );
    }
}

#[test]
fn shaped_conversion_execution_refusal_has_catalog_and_pack_rows() {
    let issue = "shaped_conversion_execution_unsupported";
    let args = [DiagnosticArg::new("issue", issue)];
    assert_eq!(
        super::semantic_spec(SemanticErrorKind::ConversionInvalid).code,
        "SEM016"
    );
    assert!(super::semantic_help(SemanticErrorKind::ConversionInvalid, &args).is_some());
    let neighbour = [DiagnosticArg::new(
        "issue",
        "conversio_assign_route_unsupported",
    )];
    assert_eq!(
        super::semantic_help(SemanticErrorKind::ConversionInvalid, &neighbour).as_deref(),
        Some("write `target ← source ↦ T` instead of `↤` for this conversion")
    );
    for lang in ["en", "la"] {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../locale/{lang}/pack.toml"));
        let text = fs::read_to_string(path).expect("read locale pack");
        let pack: toml::Table = text.parse().expect("locale pack parses");
        let row = &pack["diagnostics"][DiagnosticId::ShapedConversionExecutionUnsupported.code()];
        for field in ["message", "help"] {
            assert!(
                row.get(field)
                    .and_then(toml::Value::as_str)
                    .is_some_and(|s| !s.is_empty()),
                "{lang}: missing {field}"
            );
        }
    }
}

#[test]
fn matrix_conversion_firewall_has_localized_diagnostics() {
    for (issue, id) in [
        (
            "matrix_conversion_requires_shaped_arrow",
            DiagnosticId::MatrixConversionRequiresShapedArrow,
        ),
        (
            "matrix_conversion_shape_mismatch",
            DiagnosticId::MatrixConversionShapeMismatch,
        ),
    ] {
        let args = [DiagnosticArg::new("issue", issue)];
        let help = super::semantic_help(SemanticErrorKind::ConversionInvalid, &args).unwrap();
        assert_eq!(
            help.contains('↠'),
            id == DiagnosticId::MatrixConversionRequiresShapedArrow
        );
        for lang in ["en", "la"] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("../../locale/{lang}/pack.toml"));
            let text = fs::read_to_string(path).expect("read locale pack");
            let pack: toml::Table = text.parse().expect("locale pack parses");
            let row = &pack["diagnostics"][id.code()];
            for field in ["message", "help"] {
                let text = row[field].as_str().expect("localized field");
                assert!(!text.is_empty());
                assert_eq!(
                    text.contains('↠'),
                    field == "help" && id == DiagnosticId::MatrixConversionRequiresShapedArrow
                );
            }
        }
    }
}

#[test]
fn policy_hole_refusals_have_issue_specific_catalog_help() {
    for (issue, id, expected) in [
        (
            "policy_hole_requires_via",
            DiagnosticId::PolicyHoleRequiresVia,
            "write `via _` for an inferred policy",
        ),
        (
            "policy_hole_in_signature",
            DiagnosticId::PolicyHoleInSignature,
            "declare a policy parameter such as `<via P>` and use `via P` in the signature",
        ),
        (
            "policy_hole_unsolved",
            DiagnosticId::PolicyHoleUnsolved,
            "write an explicit policy; this policy hole could not be inferred",
        ),
        (
            "policy_hole_conflict",
            DiagnosticId::PolicyHoleConflict,
            "supply matching policies or write an explicit policy; conflicting witnesses cannot solve one `via _` hole",
        ),
    ] {
        let args = [DiagnosticArg::new("issue", issue)];
        assert_eq!(
            super::semantic_help(SemanticErrorKind::LoweringError, &args).as_deref(),
            Some(expected)
        );
        for lang in ["en", "la"] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("../../locale/{lang}/pack.toml"));
            let text = fs::read_to_string(path).expect("read locale pack");
            let pack: toml::Table = text.parse().expect("locale pack parses");
            let row = &pack["diagnostics"][id.code()];
            for field in ["message", "help"] {
                assert!(
                    row[field].as_str().is_some_and(|text| !text.is_empty()),
                    "{lang}: {id:?} {field}"
                );
            }
        }
    }
    let args = [DiagnosticArg::new("issue", "policy_hole_unknown")];
    assert!(super::semantic_help(SemanticErrorKind::LoweringError, &args).is_none());
}

#[test]
fn conversio_via_policy_param_mismatch_has_catalog_and_pack_rows() {
    let issue = "conversio_via_policy_param_mismatch";
    let args = [DiagnosticArg::new("issue", issue)];
    assert_eq!(
        super::semantic_spec(SemanticErrorKind::ConversionInvalid).code,
        "SEM016"
    );
    assert!(super::semantic_help(SemanticErrorKind::ConversionInvalid, &args).is_some());
    for lang in ["en", "la"] {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../locale/{lang}/pack.toml"));
        let text = fs::read_to_string(path).expect("read locale pack");
        let pack: toml::Table = text.parse().expect("locale pack parses");
        let row = &pack["diagnostics"][DiagnosticId::ConversionViaPolicyParamMismatch.code()];
        assert!(row["message"].as_str().unwrap().contains("{hint}"));
        assert!(!row["help"].as_str().unwrap().is_empty());
    }
}

#[test]
fn conversio_via_policy_param_inferred_sink_has_catalog_and_pack_rows() {
    let issue = "conversio_via_policy_param_inferred_sink";
    let args = [DiagnosticArg::new("issue", issue)];
    assert_eq!(
        super::semantic_spec(SemanticErrorKind::ConversionInvalid).code,
        "SEM016"
    );
    assert!(super::semantic_help(SemanticErrorKind::ConversionInvalid, &args).is_some());
    for lang in ["en", "la"] {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../locale/{lang}/pack.toml"));
        let text = fs::read_to_string(path).expect("read locale pack");
        let pack: toml::Table = text.parse().expect("locale pack parses");
        let row = &pack["diagnostics"][DiagnosticId::ConversionViaPolicyParamInferredSink.code()];
        assert!(!row["message"].as_str().unwrap().is_empty());
        assert!(!row["help"].as_str().unwrap().is_empty());
    }
}

#[test]
fn reducta_param_requires_expected_type_has_catalog_and_pack_rows() {
    let issue = "reducta_param_requires_expected_type";
    let args = [DiagnosticArg::new("issue", issue)];
    assert_eq!(
        super::semantic_spec(SemanticErrorKind::LoweringError).code,
        "SEM008"
    );
    assert!(super::semantic_help(SemanticErrorKind::LoweringError, &args).is_some());
    for lang in ["en", "la"] {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../locale/{lang}/pack.toml"));
        let text = fs::read_to_string(path).expect("read locale pack");
        let pack: toml::Table = text.parse().expect("locale pack parses");
        let row = &pack["diagnostics"]["E1791"];
        assert!(!row["message"].as_str().unwrap().is_empty(), "{lang}");
        assert!(!row["help"].as_str().unwrap().is_empty(), "{lang}");
    }
}

#[test]
fn via_slot_unknown_words_have_semantic_catalog_and_pack_rows() {
    assert_eq!(
        super::semantic_spec(SemanticErrorKind::TypeMismatch).code,
        "SEM010"
    );
    for (issue, id, expected) in [
        (
            "reducta_unknown_operator",
            DiagnosticId::ReductionUnknownOperator,
            "use a reduction operator or an enclosing via policy parameter",
        ),
        (
            "scan_unknown_operator",
            DiagnosticId::ScanUnknownOperator,
            "use a scan operator or an enclosing via policy parameter",
        ),
        (
            "sort_unknown_direction",
            DiagnosticId::SortUnknownDirection,
            "use a sort direction or an enclosing via policy parameter",
        ),
    ] {
        let args = [DiagnosticArg::new("issue", issue)];
        assert_eq!(
            super::semantic_help(SemanticErrorKind::TypeMismatch, &args).as_deref(),
            Some(expected)
        );
        for lang in ["en", "la"] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("../../locale/{lang}/pack.toml"));
            let text = fs::read_to_string(path).expect("read locale pack");
            let pack: toml::Table = text.parse().expect("locale pack parses");
            let row = &pack["diagnostics"][id.code()];
            for field in ["message", "help"] {
                assert!(
                    row[field].as_str().is_some_and(|text| !text.is_empty()),
                    "{lang}: {id:?} {field}"
                );
            }
        }
    }
}

#[test]
fn associated_size_conformance_rows_exist_in_en_and_la() {
    for locale in ["en", "la"] {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../locale/{locale}/pack.toml"));
        let text = fs::read_to_string(path).expect("read pack");
        let pack: toml::Table = text.parse().expect("parse pack");
        let diagnostics = pack["diagnostics"].as_table().expect("diagnostics table");
        let row = diagnostics[DiagnosticId::ImplementsMissingAssocSize.code()]
            .as_table()
            .expect("associated size diagnostic row");
        let message = row["message"].as_str().expect("message");
        for arg in ["genus", "size", "contract"] {
            assert!(message.contains(&format!("{{{arg}}}")), "{locale}: {arg}");
        }
        assert!(
            row["help"]
                .as_str()
                .is_some_and(|help| help.contains("{size}"))
        );
        assert!(diagnostics.contains_key(DiagnosticId::ImplementsMissingMethod.code()));
    }
}

#[test]
fn size_param_inference_help_matches_locale_packs() {
    let issue = "cannot_infer_size_param";
    let expected = "pass the size explicitly (`<size N>`) or give the result a concrete type";
    let args = [DiagnosticArg::new("issue", issue)];
    assert_eq!(
        super::semantic_help(SemanticErrorKind::TypeAnnotationAbsent, &args).as_deref(),
        Some(expected)
    );
    for lang in ["en", "la"] {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../locale/{lang}/pack.toml"));
        let text = fs::read_to_string(path).expect("read locale pack");
        let pack: toml::Table = text.parse().expect("locale pack parses");
        let row = &pack["diagnostics"][DiagnosticId::CannotInferSizeParam.code()];
        assert!(row["message"].as_str().unwrap().contains("{param}"));
        assert_eq!(row["help"].as_str(), Some(expected));
    }
}

#[test]
fn tensor_type_directed_symbolic_reshape_diagnostic_rows() {
    assert_eq!(
        super::semantic_spec(SemanticErrorKind::OperandTypesInvalid).code,
        "SEM011"
    );
    for (issue, id, expected) in [
        (
            "tensor_formata_unproven_symbolic_reshape",
            DiagnosticId::TensorFormataUnprovenSymbolicReshape,
            "use matching counts or a dominating size-parameter product equality assertion",
        ),
        (
            "tensor_formata_hole_requires_expected_type",
            DiagnosticId::TensorFormataHoleRequiresExpectedType,
            "supply a tensor type argument or an expected tensor type",
        ),
    ] {
        let args = [DiagnosticArg::new("issue", issue)];
        assert_eq!(
            super::semantic_help(SemanticErrorKind::OperandTypesInvalid, &args).as_deref(),
            Some(expected)
        );
        for lang in crate::locale::installed_locale_registry().all_ids() {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("../../locale/{lang}/pack.toml"));
            let text = fs::read_to_string(path).expect("read locale pack");
            let pack: toml::Table = text.parse().expect("locale pack parses");
            let row = &pack["diagnostics"][id.code()];
            assert!(
                row["message"]
                    .as_str()
                    .is_some_and(|message| !message.is_empty()),
                "{lang}: {id:?}"
            );
            assert!(
                row["help"].as_str().is_some_and(|help| !help.is_empty()),
                "{lang}: {id:?}"
            );
            if id == DiagnosticId::TensorFormataHoleRequiresExpectedType {
                assert!(
                    row["message"].as_str().unwrap().contains("{formata}"),
                    "{lang}: {id:?}"
                );
            }
        }
    }
}

#[test]
fn gpu_builtin_device_function_help_names_surviving_surfaces() {
    let args = [DiagnosticArg::new(
        "issue",
        "gpu_builtin_device_function_required",
    )];
    assert_eq!(
        super::semantic_help(SemanticErrorKind::OperandTypesInvalid, &args).as_deref(),
        Some(
            "call GPU builtins only inside @ nucleum functions or manifest-declared @ fragment stages"
        )
    );
}

#[test]
fn verte_source_not_constructor_has_catalog_and_locale_rows() {
    let issue = "verte_source_not_constructor";
    let args = [DiagnosticArg::new("issue", issue)];
    assert_eq!(
        super::semantic_spec(SemanticErrorKind::OperandTypesInvalid).code,
        "SEM011"
    );
    assert!(super::semantic_help(SemanticErrorKind::OperandTypesInvalid, &args).is_some());
    for lang in ["en", "la", "ar", "hi", "th-TH", "vi", "zh-Hans", "zh-Hant"] {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../locale/{lang}/pack.toml"));
        let text = fs::read_to_string(path).expect("read locale pack");
        let pack: toml::Table = text.parse().expect("locale pack parses");
        let row = &pack["diagnostics"][DiagnosticId::VerteSourceNotConstructor.code()];
        assert!(
            row["message"].as_str().is_some_and(|s| !s.is_empty()),
            "{lang}"
        );
        assert!(
            row["help"].as_str().is_some_and(|s| !s.is_empty()),
            "{lang}"
        );
    }
}

#[test]
fn semantic_help_explicit_issue_overrides_typed_id() {
    let args = [DiagnosticArg::new(
        "issue",
        "tensor_slice_view_target_unsupported",
    )];
    assert_eq!(
        super::semantic_help_for_id(
            Some(DiagnosticId::TensorSliceViewRequiresStaticShape),
            SemanticErrorKind::LoweringError,
            &args,
        )
        .as_deref(),
        Some("use a supported target")
    );
    assert_eq!(
        super::semantic_help_for_id(None, SemanticErrorKind::LoweringError, &args).as_deref(),
        Some("use a supported target")
    );
}

#[test]
fn tensor_window_semantic_ids_have_help() {
    for (id, expected) in [
        (
            DiagnosticId::TensorSliceViewRequiresStaticShape,
            "use a statically known shape",
        ),
        (
            DiagnosticId::TensorSliceViewTargetUnsupported,
            "use a supported target",
        ),
    ] {
        assert_eq!(
            super::semantic_help_for_id(Some(id), SemanticErrorKind::LoweringError, &[]).as_deref(),
            Some(expected)
        );
    }
}

#[test]
fn lifetime_view_escape_help_uses_first_issue_and_category() {
    for (issue, expected) in [
        (
            "ref_view_escape_return",
            "return a ref view only when its roots are borrowed inputs",
        ),
        (
            "ref_view_escape_store",
            "keep the view in a local ref binding instead of storing it",
        ),
        (
            "ref_view_escape_closure",
            "pass the source to the closure instead of capturing the view",
        ),
    ] {
        let args = [DiagnosticArg::new("issue", issue)];
        assert_eq!(
            super::semantic_help(SemanticErrorKind::LifetimeMismatch, &args).as_deref(),
            Some(expected)
        );
        assert_eq!(
            super::semantic_help(SemanticErrorKind::TypeMismatch, &args),
            None
        );
    }
    let args = [
        DiagnosticArg::new("issue", "unknown"),
        DiagnosticArg::new("issue", "ref_view_escape_return"),
    ];
    assert_eq!(
        super::semantic_help(SemanticErrorKind::LifetimeMismatch, &args),
        None
    );
    assert_eq!(
        super::semantic_help(SemanticErrorKind::LifetimeMismatch, &[]),
        None
    );
}

#[test]
fn shadowed_builtin_help_prefers_console_then_rename() {
    let kind = SemanticErrorKind::Warning(crate::WarningKind::EmptyMarkerShadowing);
    let issue = DiagnosticArg::new("issue", "builtin_word_shadowed");
    let console = DiagnosticArg::new("console", "");
    let rename = DiagnosticArg::new("rename", "");
    let word = DiagnosticArg::new("word", "length");
    assert_eq!(
        super::semantic_help(
            kind,
            &[issue.clone(), console, rename.clone(), word.clone()]
        )
        .as_deref(),
        Some("import from \"norma:console\" and reach the built-in as `console.print()`")
    );
    assert_eq!(
        super::semantic_help(kind, &[issue.clone(), rename, word.clone()]).as_deref(),
        Some("rename the binding to use the output statement")
    );
    assert_eq!(
        super::semantic_help(kind, &[issue.clone(), word]).as_deref(),
        Some("reach it as `x.length()`")
    );
    assert_eq!(super::semantic_help(kind, &[issue]), None);
}

#[test]
fn shaped_conversion_admission_diagnostics_have_localized_rows() {
    for lang in ["en", "la"] {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../locale/{lang}/pack.toml"));
        let pack: toml::Table = fs::read_to_string(path).unwrap().parse().unwrap();
        for id in [
            DiagnosticId::ShapedConversionOperandInvalid,
            DiagnosticId::ShapedConversionFamilyMismatch,
            DiagnosticId::ShapedConversionShapeMismatch,
        ] {
            let row = &pack["diagnostics"][id.code()];
            for field in ["message", "help"] {
                assert!(
                    row[field].as_str().is_some_and(|text| !text.is_empty()),
                    "{lang} {id:?} {field}"
                );
            }
        }
    }
}

#[test]
fn payload_variant_requires_constructor_has_catalog_and_locale_rows() {
    let args = [DiagnosticArg::new(
        "issue",
        "payload_variant_requires_constructor",
    )];
    assert!(super::semantic_help(SemanticErrorKind::OperandTypesInvalid, &args).is_some());
    for lang in ["en", "la", "ar", "hi", "th-TH", "vi", "zh-Hans", "zh-Hant"] {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../locale/{lang}/pack.toml"));
        let text = fs::read_to_string(path).expect("read locale pack");
        let pack: toml::Table = text.parse().expect("locale pack parses");
        let row = &pack["diagnostics"][DiagnosticId::PayloadVariantRequiresConstructor.code()];
        assert!(
            row["message"].as_str().is_some_and(|s| !s.is_empty()),
            "{lang}"
        );
        assert!(
            row["help"].as_str().is_some_and(|s| !s.is_empty()),
            "{lang}"
        );
    }
}

#[test]
fn byte_codec_help_names_bounded_conversion_and_float_widths() {
    let help = super::semantic_help_for_id(
        Some(DiagnosticId::NumericToBytesUnspecified),
        SemanticErrorKind::ConversionInvalid,
        &[],
    )
    .unwrap();
    assert!(help.contains("list<b8, [N]>"), "{help}");
    assert!(help.contains("via le") && help.contains("via be"), "{help}");
    let help = super::semantic_help_for_id(
        Some(DiagnosticId::BytesEndianWidthMismatch),
        SemanticErrorKind::ConversionInvalid,
        &[],
    )
    .unwrap();
    assert!(help.contains("f32") && help.contains("f64"), "{help}");
}

#[test]
fn associated_size_bound_help_has_distinct_identities() {
    for (id, issue, expected) in [
        (
            radix_diagnostics::DiagnosticId::AssocSizeParamUnbounded,
            "assoc_size_param_unbounded",
            "add an interface bound that requires this associated size",
        ),
        (
            radix_diagnostics::DiagnosticId::AssocSizeMemberUnknown,
            "assoc_size_member_unknown",
            "use an associated size required by an interface bound",
        ),
    ] {
        let args = [DiagnosticArg::new("issue", issue)];
        assert_eq!(
            super::semantic_help(SemanticErrorKind::TypeMismatch, &args).as_deref(),
            Some(expected)
        );
        assert_eq!(
            super::semantic_help_for_id(Some(id), SemanticErrorKind::TypeMismatch, &[]).as_deref(),
            Some(expected)
        );
    }
}
