//! Tests for diagnostic rendering (plain, expanded, with reader packs).
//! Proves: plain/expanded formats include code, location, source line;
//! bidi controls are escaped; reader-pack template substitution works;
//! missing templates degrade gracefully.

use super::render_one_text;
use crate::diagnostics::{Diagnostic, DiagnosticArg, DiagnosticPhase, Severity};
use crate::lexer::Span;
use crate::locale::{DiagnosticTemplateRenderError, LocalePack, LocalePackIssue, LocalePackLoadError, TemplateField};

// Fix the destination for snapshot assertions regardless of the test runner's stderr.
fn render_plain(diag: &Diagnostic) -> String {
    super::render_plain_text(diag, None, false).expect("render plain")
}

fn render_plain_with_pack(diag: &Diagnostic, pack: &LocalePack) -> Result<String, DiagnosticTemplateRenderError> {
    super::render_plain_text(diag, Some(pack), false)
}

fn render_expanded(diag: &Diagnostic) -> String {
    super::render_expanded_text(diag, None, false).expect("render expanded")
}

fn render_expanded_with_pack(diag: &Diagnostic, pack: &LocalePack) -> Result<String, DiagnosticTemplateRenderError> {
    super::render_expanded_text(diag, Some(pack), false)
}

fn render_expanded_diagnostics(diagnostics: &[Diagnostic]) -> String {
    super::render_expanded_diagnostics_text(diagnostics, false)
}

fn render_expanded_diagnostics_with_pack(
    diagnostics: &[Diagnostic],
    pack: &LocalePack,
) -> Result<String, DiagnosticTemplateRenderError> {
    super::render_expanded_diagnostics_with_pack_text(diagnostics, pack, false)
}

#[test]
fn plain_render_includes_code_location_source_and_help() {
    let diagnostic = Diagnostic::error("expected identifier")
        .with_phase(DiagnosticPhase::Parse)
        .with_code("PARSE001")
        .with_file("input.fab")
        .with_span(Span { start: 4, end: 9 })
        .with_source_line("fixum 123")
        .with_help("add a name");

    assert_eq!(render_plain(&diagnostic), "error[PARSE001]: input.fab:4\n  | fixum 123");
}

/// Byte offsets printed as `file:N` leak past physical EOF (`main.fab:1846` in a 93-line file).
#[test]
fn plain_render_file_line_stays_within_physical_source_length() {
    let mut source = String::new();
    for _ in 0..5 {
        source.push_str("line\n");
    }
    source.push_str("boom token\n");
    let start = u32::try_from(source.find("boom").expect("boom")).expect("fits u32");
    let line_count = u32::try_from(source.lines().count()).expect("fits u32");
    assert!(
        start > line_count,
        "reproducer needs a byte offset past the physical line count ({start} > {line_count})"
    );

    let diagnostic = Diagnostic::error("expected identifier")
        .with_phase(DiagnosticPhase::Parse)
        .with_code("PARSE001")
        .with_source_context("main.fab", &source, Span { start, end: start + 4 });
    let rendered = render_plain(&diagnostic);

    assert!(
        rendered.contains(&format!("main.fab:{line_count}")),
        "plain location must be a physical line ≼ {line_count}: {rendered}"
    );
    assert!(
        !rendered.contains(&format!("main.fab:{start}")),
        "byte offset must not leak as a line number: {rendered}"
    );
}

#[test]
fn plain_render_omits_issue_suffix_from_flat_code_label() {
    let diagnostic = Diagnostic::from_id_bridged(radix_diagnostics::DiagnosticId::UnknownIdentifier)
        .with_phase(DiagnosticPhase::Analysis)
        .with_file("input.fab")
        .with_span(Span { start: 5, end: 12 });

    assert_eq!(render_plain(&diagnostic), "error[E0510]: input.fab:5");
}

/// Package envelopes retain their specific failure prose.
#[test]
fn plain_render_shows_message_for_issueless_package_envelope() {
    let diagnostic = Diagnostic::from_id_bridged_with_message(
        radix_diagnostics::DiagnosticId::PackageBuildFailed,
        "could not encode FHIR package: boom",
    )
    .with_file("foo");

    let rendered = render_plain(&diagnostic);

    assert!(rendered.contains("error[E0470]: foo"), "{rendered}");
    assert!(rendered.contains(diagnostic.message.as_str()), "{rendered}");
}

#[test]
fn plain_render_shows_package_envelope_with_issue() {
    let diagnostic = Diagnostic::from_id_bridged_with_message(
        radix_diagnostics::DiagnosticId::PackageBuildFailed,
        "could not encode FHIR package: boom",
    )
    .with_file("foo")
    .with_args(vec![DiagnosticArg::new("issue", "package_path_missing")]);

    let rendered = render_plain(&diagnostic);

    assert!(rendered.contains("error[E0470]: foo"), "{rendered}");
    assert!(rendered.contains(diagnostic.message.as_str()), "{rendered}");
}

#[test]
fn spanless_structured_package_envelopes_render_in_all_modes() {
    let pack = LocalePack::from_toml_str(PKG_ROW_PACK).expect("pack");
    for (id, issue, detail) in [
        (
            radix_diagnostics::DiagnosticId::PackageBuildFailed,
            "go_toolchain_unavailable",
            "Go toolchain unavailable",
        ),
        (
            radix_diagnostics::DiagnosticId::PackageFeatureNotYet,
            "leaf_unsupported_on_target_not_yet",
            "stdio leaf unsupported (route consolum:hauri)",
        ),
    ] {
        let diagnostic = Diagnostic::from_id_bridged_with_message(id, detail)
            .with_args(vec![DiagnosticArg::new("issue", issue)])
            .with_help("specific help");
        let plain = render_plain(&diagnostic);
        assert!(plain.contains(detail));
        assert!(plain.contains("specific help"));
        assert!(
            render_plain_with_pack(&diagnostic, &pack)
                .expect("plain")
                .contains(detail)
        );
        let expanded = render_expanded(&diagnostic);
        assert!(expanded.contains(detail));
        assert!(expanded.contains("specific help"));
        assert!(
            render_expanded_with_pack(&diagnostic, &pack)
                .expect("expanded")
                .contains(detail)
        );
        let pretty = render_one_text(&diagnostic, &[], Some(&pack)).expect("pretty");
        assert!(pretty.contains(detail), "{pretty}");
    }
}

/// A span-bearing package refusal names a source site, so its own reason must
/// render instead of leaving the E0470 block blank. The observed case is an
/// invalid-MIR validation failure in an imported Norma module.
#[test]
fn plain_and_expanded_package_envelope_with_issue_and_span_render_the_reason() {
    let diagnostic = Diagnostic::from_id_bridged_with_message(
        radix_diagnostics::DiagnosticId::PackageBuildFailed,
        "textus index range bounds are not numerus",
    )
    .with_phase(DiagnosticPhase::Mir)
    .with_file("native/norma/src/text.fab")
    .with_span(Span { start: 1330, end: 1350 })
    .with_source_line("        out ← out + s[i ‥ i + 1]")
    .with_args(vec![DiagnosticArg::new(
        "issue",
        "mir_validation_textus_index_range_bounds_are_not_numerus",
    )]);

    let plain = render_plain(&diagnostic);
    assert!(
        plain.contains("error[E0470]: native/norma/src/text.fab:1330: textus index range bounds are not numerus"),
        "{plain}"
    );

    let expanded = render_expanded(&diagnostic);
    assert!(
        expanded.contains("message: textus index range bounds are not numerus"),
        "{expanded}"
    );
}

#[test]
fn en_pkg001_issue_rows_render_with_raising_site_arguments() {
    use radix_diagnostics::DiagnosticId;
    let pack = LocalePack::from_toml_str(include_str!("../../../../locale/en/pack.toml")).expect("English locale pack");
    let pkg_rows: &[(DiagnosticId, &[&str])] = &[
        (DiagnosticId::PackageTargetUnsupported, &["target"]),
        (DiagnosticId::PackageEditionUnsupported, &["edition", "accepted"]),
        (DiagnosticId::ContractTargetMismatch, &["required", "target"]),
        (DiagnosticId::InvalidArgs, &["code", "detail"]),
        (DiagnosticId::DeviceNoneAdmitted, &["code", "detail"]),
        (DiagnosticId::DeviceUnavailable, &["code", "detail"]),
        (DiagnosticId::DeviceBudgetExceeded, &["code", "detail"]),
        (DiagnosticId::DeviceOutOfMemory, &["code", "detail"]),
        (DiagnosticId::DeviceUnsupported, &["code", "detail"]),
        (DiagnosticId::DeviceUnsupportedNotYet, &["code", "detail"]),
        (DiagnosticId::DeviceInvalidHandle, &["code", "detail"]),
        (DiagnosticId::DeviceInternal, &["code", "detail"]),
        (DiagnosticId::DeviceKernelFault, &["code", "detail"]),
        (DiagnosticId::Internal, &["code", "detail"]),
        (DiagnosticId::Forbidden, &["code", "detail"]),
        (DiagnosticId::Timeout, &["code", "detail"]),
        (DiagnosticId::DeviceRunFailed, &["code", "detail"]),
        (DiagnosticId::KernelTargetRequirementsNotMet, &["kernel", "target", "detail"]),
        (DiagnosticId::ClusterConfigurationInvalid, &["detail"]),
        (DiagnosticId::CCompilerUnavailable, &[]),
        (
            DiagnosticId::DeviceDependencyCycle,
            &["writer", "reader", "buffer", "writer_at", "reader_at"],
        ),
        (DiagnosticId::DeviceBufferUninitialized, &["buffer"]),
        (DiagnosticId::DeviceKernelAbiUnsupported, &["kernel", "device"]),
        (DiagnosticId::DeviceKernelDecompositionUnsupported, &["kernel", "device"]),
        (DiagnosticId::DeviceTargetLimit, &["device", "reason"]),
        (DiagnosticId::DeviceRuntimeFailure, &["device", "reason"]),
        (DiagnosticId::CRuntimeUnavailable, &["detail"]),
        (DiagnosticId::CCompileFailed, &["step", "compiler", "detail"]),
        (DiagnosticId::CLinkFailed, &["step", "compiler", "detail"]),
        (DiagnosticId::WasmBrowserGlueUnresolvedImport, &["module", "field"]),
        (DiagnosticId::PackageDeviceProvidersInvalid, &["detail"]),
        (DiagnosticId::PackageDeviceStepsRetired, &["detail"]),
        (DiagnosticId::PackageSwiftMergeCollision, &["detail"]),
        (DiagnosticId::InvalidMirRuntimeGenericShapeHasNoStableFormalCarrierWitness, &[]),
        (DiagnosticId::InvalidMirAppliedClassFieldMaterializationLimitExceeded, &[]),
        (DiagnosticId::EvmUnsupported, &["shape", "reason"]),
    ];

    let mut rendered_count = 0usize;
    for &(id, names) in pkg_rows {
        let flat_code = id.code();
        if !pack.diagnostics.contains_key(flat_code) {
            continue;
        }
        rendered_count += 1;
        let args: Vec<DiagnosticArg> = names
            .iter()
            .map(|name| DiagnosticArg::new(*name, format!("sample-{name}")))
            .collect();
        let diagnostic = Diagnostic::from_id_bridged_with_message(id, "sample package failure")
            .with_file("package")
            .with_args(args);
        let rendered = render_plain_with_pack(&diagnostic, &pack)
            .unwrap_or_else(|error| panic!("{flat_code} ({id:?}) failed to render: {error}"));
        assert!(
            !contains_template_hole(&rendered),
            "{flat_code} ({id:?}) rendered an unfilled template hole: {rendered}"
        );
    }
    assert!(rendered_count > 0, "package diagnostic rows exist");
}

/// `E0475` is the GPU-less default-run refusal. Its rendered message must lead
/// with the actionable detail (the CPU selection hint), not a generic "device
/// operation ... failed" envelope; discovery notes stay in named args.
#[test]
fn device_none_admitted_renders_the_cpu_hint_first() {
    use radix_diagnostics::DiagnosticId;
    let pack = LocalePack::from_toml_str(include_str!("../../../../locale/en/pack.toml")).expect("English locale pack");
    let detail = "`--device cpu` selects the cpu device class; `auto` admitted zero GPU devices";
    let diagnostic = Diagnostic::from_id_bridged_with_message(DiagnosticId::DeviceNoneAdmitted, "fallback")
        .with_phase(DiagnosticPhase::Tool)
        .with_file("halve.fab")
        .with_args(vec![
            DiagnosticArg::new("code", "E_DEVICE_NONE_ADMITTED"),
            DiagnosticArg::new("detail", detail),
            DiagnosticArg::new("refusal_note", "amd: no HIP runtime library"),
        ]);

    let rendered = render_plain_with_pack(&diagnostic, &pack).expect("E0475 renders");
    assert!(
        rendered.starts_with("error[E0475]: halve.fab: `--device cpu`"),
        "the cpu hint leads the rendered message: {rendered}"
    );
    assert!(
        !rendered.contains("device operation"),
        "the generic device-operation envelope does not bury the hint: {rendered}"
    );
    let expanded = render_expanded_with_pack(&diagnostic, &pack).expect("E0475 expanded");
    assert!(
        expanded.contains(&format!("message: {detail}")),
        "the expanded form keeps the detail as the whole message: {expanded}"
    );
}

#[test]
fn reduction_prelude_issue_rows_render_in_english_and_latin() {
    use radix_diagnostics::DiagnosticId;
    let packs = [
        include_str!("../../../../locale/en/pack.toml"),
        include_str!("../../../../locale/la/pack.toml"),
    ];
    let ids = [
        DiagnosticId::ReductionPreludeRequiresTerm,
        DiagnosticId::ReductionPreludeRequiresRawBinder,
        DiagnosticId::ReductionPreludeRawBinderAliasesAuthored,
        DiagnosticId::ReductionPreludeRequiresInitializedLocal,
        DiagnosticId::ReductionPreludeRequiresAuthoredFinalBinder,
    ];
    for source in packs {
        let pack = LocalePack::from_toml_str(source).expect("locale pack");
        for id in ids {
            let flat_code = id.code();
            assert!(pack.diagnostics.contains_key(flat_code), "missing {flat_code} ({id:?})");
            let diagnostic = Diagnostic::from_id_bridged_with_message(id, "fallback");
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|error| panic!("{flat_code} ({id:?}): {error}"))
                .expect("flat row");
            assert!(!rendered.message.is_empty());
            assert_ne!(rendered.message, diagnostic.message, "{id:?} used the fallback");
            assert!(!contains_template_hole(&rendered.message));
            let help = rendered.help.expect("row help");
            assert!(!help.is_empty());
            assert!(!contains_template_hole(&help));
        }
    }
}

fn contains_template_hole(text: &str) -> bool {
    text.match_indices('{').any(|(start, _)| {
        text[start + 1..].split_once('}').is_some_and(|(field, _)| {
            !field.is_empty()
                && field
                    .chars()
                    .all(|character| character.is_ascii_alphanumeric() || character == '_')
                && field
                    .chars()
                    .next()
                    .is_some_and(|character| character.is_ascii_alphabetic() || character == '_')
        })
    })
}

const PKG_ROW_PACK: &str = r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0470]
message = "package build failed"

[diagnostics.E0501]
message = "row for {thing}"
help = "row help"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#;

#[test]
fn pack_render_shows_package_flat_row_with_args_and_help() {
    let pack = LocalePack::from_toml_str(PKG_ROW_PACK).expect("pack");
    let diagnostic = Diagnostic::from_id_bridged_with_message(
        radix_diagnostics::DiagnosticId::PackageTargetUnsupported,
        "prose fallback",
    )
    .with_file("foo")
    .with_args(vec![DiagnosticArg::new("thing", "cargo")]);

    let rendered = render_plain_with_pack(&diagnostic, &pack).expect("render");

    assert!(rendered.contains("error[E0501]: foo: row for cargo"), "{rendered}");
    assert!(rendered.contains("= help: row help"), "{rendered}");
}

#[test]
fn pack_render_keeps_rowless_and_issueless_package_envelope_unchanged() {
    let pack = LocalePack::from_toml_str(PKG_ROW_PACK).expect("pack");
    let rowless =
        Diagnostic::from_id_bridged_with_message(radix_diagnostics::DiagnosticId::PackageBuildFailed, "prose fallback")
            .with_file("foo")
            .with_args(vec![DiagnosticArg::new("issue", "no_row")]);
    let issueless =
        Diagnostic::from_id_bridged_with_message(radix_diagnostics::DiagnosticId::PackageBuildFailed, "prose fallback")
            .with_file("foo");

    let rowless = render_plain_with_pack(&rowless, &pack).expect("render");
    let issueless = render_plain_with_pack(&issueless, &pack).expect("render");

    assert_eq!(rowless, "error[E0470]: foo: prose fallback");
    assert_eq!(issueless, "error[E0470]: foo: prose fallback");
}

#[test]
fn plain_render_omits_the_empty_location_slot_of_a_file_less_diagnostic() {
    let diagnostic =
        Diagnostic::from_id_bridged_with_message(radix_diagnostics::DiagnosticId::PackageBuildFailed, "no file here");

    assert_eq!(render_plain(&diagnostic), "error[E0470]: no file here");
}

#[test]
fn plain_render_keeps_embedded_source_line_copyable_without_isolation() {
    let diagnostic = Diagnostic::error("expected identifier")
        .with_phase(DiagnosticPhase::Parse)
        .with_code("PARSE001")
        .with_file("arabic.fab")
        .with_span(Span { start: 0, end: 9 })
        .with_source_line("إذا x { nota \"ok\" }");

    assert_eq!(
        render_plain(&diagnostic),
        "error[PARSE001]: arabic.fab:0\n  | إذا x { nota \"ok\" }"
    );
}

#[test]
fn text_render_escapes_bidi_controls_in_message_and_help() {
    let raw = '\u{202E}';
    let diagnostic = Diagnostic::error(format!("bad {raw} text"))
        .with_phase(DiagnosticPhase::Parse)
        .with_file("bidi.fab")
        .with_help(format!("remove {raw} control"));

    let plain = render_plain(&diagnostic);
    let expanded = render_expanded(&diagnostic);

    assert!(!plain.contains(raw), "{plain:?}");
    assert!(!expanded.contains(raw), "{expanded:?}");
    assert!(plain.contains("U+202E"), "{plain:?}");
    assert!(expanded.contains("U+202E"), "{expanded:?}");
}

/// A hostile source line must not drive the terminal: OSC, C0, and DEL bytes
/// render as their `U+XXXX` spellings without adding directional marks around the excerpt.
#[test]
fn plain_render_escapes_osc_c0_and_del_bytes_in_source_line() {
    let line = "ok \u{1B}]0;pwned\u{7}x \u{1}mid\u{7F}";
    let diagnostic = Diagnostic::error("bad token")
        .with_phase(DiagnosticPhase::Parse)
        .with_file("evil.fab")
        .with_span(Span { start: 0, end: 1 })
        .with_source_line(line);

    let rendered = render_plain(&diagnostic);

    assert!(
        !rendered.contains('\u{1B}')
            && !rendered.contains('\u{7}')
            && !rendered.contains('\u{1}')
            && !rendered.contains('\u{7F}'),
        "raw control byte survived: {rendered:?}"
    );
    assert!(
        rendered.contains("U+001B]0;pwnedU+0007x U+0001midU+007F"),
        "escaped form missing: {rendered:?}"
    );
    assert!(
        !rendered.contains('\u{2068}') && !rendered.contains('\u{2069}'),
        "plain output must not add bidi isolation: {rendered:?}"
    );
}

/// Renderer-added isolation is gone, but isolates genuinely present in the
/// source are still escaped so a copy cannot smuggle directional controls.
#[test]
fn plain_and_expanded_renderers_escape_source_supplied_isolates() {
    let diagnostic = Diagnostic::error("bad token")
        .with_phase(DiagnosticPhase::Parse)
        .with_file("bidi.fab")
        .with_span(Span { start: 0, end: 1 })
        .with_source_line("a \u{2068}b\u{2069}");

    let plain = render_plain(&diagnostic);
    let expanded = render_expanded(&diagnostic);

    assert!(plain.contains("a U+2068bU+2069"), "{plain:?}");
    assert!(expanded.contains("source: a U+2068bU+2069"), "{expanded:?}");
    assert!(!plain.contains('\u{2068}') && !plain.contains('\u{2069}'), "{plain:?}");
    assert!(!expanded.contains('\u{2068}') && !expanded.contains('\u{2069}'), "{expanded:?}");
}

#[test]
fn expanded_render_escapes_osc_c0_and_del_bytes_in_source_line() {
    let diagnostic = Diagnostic::error("bad token")
        .with_phase(DiagnosticPhase::Parse)
        .with_file("evil.fab")
        .with_span(Span { start: 0, end: 1 })
        .with_source_line("ok \u{1B}]0;pwned\u{7}x \u{1}mid\u{7F}");

    let rendered = render_expanded(&diagnostic);

    assert!(
        !rendered.contains('\u{1B}') && !rendered.contains('\u{7}') && !rendered.contains('\u{7F}'),
        "raw control byte survived: {rendered:?}"
    );
    assert!(
        rendered.contains("source: ok U+001B]0;pwnedU+0007x U+0001midU+007F"),
        "escaped, isolated source line missing: {rendered:?}"
    );
}

/// The ariadne path reads the raw source (span offsets stay byte-exact) and
/// the control policy is applied to what it rendered. The renderer's own SGR
/// color sequences must survive; every attacker escape use loses its ESC.
#[test]
fn ariadne_render_escapes_source_controls_and_keeps_labeled_span() {
    let source = "main {\n  let evil = \"a\u{1B}]0;pwned\u{7}b\";\n}\n";
    let diagnostic = Diagnostic::error("bad token")
        .with_phase(DiagnosticPhase::Parse)
        .with_file("evil.fab")
        .with_span(Span { start: 20, end: 22 });

    let rendered =
        render_one_text(&diagnostic, &[("evil.fab".to_owned(), source.to_owned())], None).expect("ariadne render");

    assert!(!rendered.contains('\u{7}'), "raw BEL survived: {rendered:?}");
    assert!(!rendered.contains("\u{1B}]"), "raw OSC survived: {rendered:?}");

    let visible = strip_sgr_sequences(&rendered);
    assert!(visible.contains("U+001B]0;pwnedU+0007"), "escaped form missing: {visible:?}");
    assert!(
        visible.contains("let evil"),
        "raw-source echo missing (spans must stay on raw offsets): {visible:?}"
    );
    assert!(
        visible.contains("evil.fab:2:14"),
        "span label must land on the raw-offset line:column: {visible:?}"
    );
    assert!(visible.contains("bad token"), "span label message missing: {visible:?}");
}

/// Drop well-formed SGR sequences so assertions see the report's visible text.
fn strip_sgr_sequences(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while !rest.is_empty() {
        let sgr_len = if rest.starts_with('\u{1B}') {
            super::sgr_sequence_len(rest)
        } else {
            0
        };
        if sgr_len > 0 {
            rest = &rest[sgr_len..];
        } else {
            let ch = rest.chars().next().expect("non-empty rest");
            out.push(ch);
            rest = &rest[ch.len_utf8()..];
        }
    }
    out
}

#[test]
fn expanded_render_degrades_missing_file_and_span() {
    let diagnostic = Diagnostic::warning("target ignored")
        .with_phase(DiagnosticPhase::Tool)
        .with_severity(Severity::Info);

    assert_eq!(
        render_expanded(&diagnostic),
        "info[uncoded] tool <unknown>\nphase: tool\nfile: <unknown>\nspan: <none>\nmessage: target ignored"
    );
}

#[test]
fn expanded_batch_uses_blank_line_separators() {
    let diagnostics = vec![
        Diagnostic::error("first").with_file("a.fab"),
        Diagnostic::warning("second").with_file("b.fab"),
    ];

    assert_eq!(
        render_expanded_diagnostics(&diagnostics),
        "error[uncoded] tool a.fab\nphase: tool\nfile: a.fab\nspan: <none>\nmessage: first\n\nwarning[uncoded] tool b.fab\nphase: tool\nfile: b.fab\nspan: <none>\nmessage: second"
    );
}

#[test]
fn expanded_render_keeps_source_line_copyable_without_isolation() {
    let diagnostic = Diagnostic::error("expected identifier")
        .with_phase(DiagnosticPhase::Parse)
        .with_code("PARSE001")
        .with_file("arabic.fab")
        .with_span(Span { start: 0, end: 9 })
        .with_source_line("إذا x { nota \"ok\" }");

    assert_eq!(
        render_expanded(&diagnostic),
        "error[PARSE001] parse arabic.fab\nphase: parse\nfile: arabic.fab\nspan: 0..9\nsource: إذا x { nota \"ok\" }"
    );
}

#[test]
fn plain_render_with_pack_uses_explicit_pack_template_text() {
    let pack = token_pack();
    let diagnostic = Diagnostic::from_id_bridged(radix_diagnostics::DiagnosticId::FunctionNameAbsent)
        .with_phase(DiagnosticPhase::Parse)
        .with_file("token.fab")
        .with_span(Span { start: 0, end: 8 })
        .with_source_line("functio")
        .with_args(vec![DiagnosticArg::new("name", "salve")]);

    assert_eq!(
        render_plain_with_pack(&diagnostic, &pack).expect("pack plain render"),
        "error[E0326]: token.fab:0: MSG:salve:KW_FUNCTIO\n  | functio\n  = help: HELP:TY_TEXTUS"
    );
}

#[test]
fn plain_render_with_pack_missing_template_uses_code_only() {
    let pack = token_pack();
    let diagnostic = Diagnostic::warning("target ignored")
        .with_phase(DiagnosticPhase::Tool)
        .with_code("ERR037")
        .with_file("tool.fab")
        .with_help("remove it");

    assert_eq!(
        render_plain_with_pack(&diagnostic, &pack).expect("missing template falls back to code"),
        "warning[ERR037]: tool.fab"
    );
}

#[test]
fn expanded_render_with_pack_uses_explicit_pack_template_text() {
    let pack = token_pack();
    let diagnostic = Diagnostic::from_id_bridged(radix_diagnostics::DiagnosticId::FunctionNameAbsent)
        .with_phase(DiagnosticPhase::Parse)
        .with_file("token.fab")
        .with_args(vec![DiagnosticArg::new("name", "salve")]);

    assert_eq!(
        render_expanded_with_pack(&diagnostic, &pack).expect("pack expanded render"),
        "error[E0326] parse token.fab\nphase: parse\nfile: token.fab\nspan: <none>\nmessage: MSG:salve:KW_FUNCTIO\nhelp: HELP:TY_TEXTUS"
    );
}

#[test]
fn expanded_batch_render_with_pack_keeps_default_text_when_template_missing() {
    let pack = token_pack();
    let diagnostics = vec![
        Diagnostic::from_id_bridged(radix_diagnostics::DiagnosticId::FunctionNameAbsent)
            .with_phase(DiagnosticPhase::Parse)
            .with_file("token.fab")
            .with_args(vec![DiagnosticArg::new("name", "salve")]),
        Diagnostic::warning("target ignored")
            .with_phase(DiagnosticPhase::Tool)
            .with_code("ERR037")
            .with_file("tool.fab"),
    ];

    assert_eq!(
        render_expanded_diagnostics_with_pack(&diagnostics, &pack).expect("pack expanded batch"),
        "error[E0326] parse token.fab\nphase: parse\nfile: token.fab\nspan: <none>\nmessage: MSG:salve:KW_FUNCTIO\nhelp: HELP:TY_TEXTUS\n\nwarning[ERR037] tool tool.fab\nphase: tool\nfile: tool.fab\nspan: <none>"
    );
}

const MISSING_PLACEHOLDER_PACK: &str = r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0326]
message = "expected {missing}"
help = "add {missing} here"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#;

#[test]
fn uncatalogued_codegen_issues_keep_the_backend_message_with_a_pack() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0002]
message = "localized generic codegen failure"
help = "localized generic help"

[diagnostics.E0003]
message = "localized initialization cycle refusal"
help = "break the cycle"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("test pack should validate");
    let backend_message = "unsupported on target c: import (library modules)";
    let diagnostic =
        Diagnostic::codegen_error(backend_message).with_args(vec![DiagnosticArg::new("issue", "c_target_unsupported")]);
    let rendered = render_expanded_with_pack(&diagnostic, &pack).expect("render backend refusal");
    assert!(rendered.contains(backend_message), "{rendered}");
    assert!(!rendered.contains("localized generic codegen failure"), "{rendered}");
    assert!(!rendered.contains("locale pack missing row"), "{rendered}");

    let known = Diagnostic::codegen_error("base message")
        .with_args(vec![DiagnosticArg::new("issue", "c_constant_initialization_cycle")]);
    let known_rendered = render_expanded_with_pack(&known, &pack).expect("render known codegen id");
    assert!(known_rendered.contains("localized initialization cycle refusal"));
}

/// A template placeholder the emit site did not supply must not abort the run
///: the base message renders with a note naming the placeholder.
#[test]
fn render_with_pack_falls_back_when_placeholder_is_missing() {
    let pack = LocalePack::from_toml_str(MISSING_PLACEHOLDER_PACK).expect("pack should validate");
    let diagnostic = Diagnostic::from_id_bridged_with_message(
        radix_diagnostics::DiagnosticId::FunctionNameAbsent,
        "expected function name",
    )
    .with_file("bad.fab");

    let plain = render_plain_with_pack(&diagnostic, &pack).expect("missing placeholder falls back");
    assert!(plain.contains("expected function name"), "base message kept: {plain}");
    assert!(
        plain.contains("[locale pack template missing placeholder: E0326.message {missing}]"),
        "note names the placeholder: {plain}"
    );

    let expanded =
        render_expanded_with_pack(&diagnostic, &pack).expect("missing placeholder falls back in expanded mode");
    assert!(
        expanded.contains("[locale pack template missing placeholder: E0326.message {missing}]"),
        "{expanded}"
    );

    // Batch rendering keeps going: the other diagnostic still renders.
    let other = Diagnostic::error("other failure").with_file("bad.fab");
    let batch =
        render_expanded_diagnostics_with_pack(&[diagnostic, other], &pack).expect("batch render does not abort");
    assert!(batch.contains("other failure"), "{batch}");
}

/// A pack that must quote Faber's own braced syntax (E0075's `u{...}`,
/// E0538's `_ { … }`) uses `{{` as the literal-brace escape.
#[test]
fn render_with_pack_doubled_brace_renders_literal_brace() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0075]
message = "unknown escape {escape}; write u{{...} for a braced hex escape {name}"
help = "replace {escape} with u{{...}"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("doubled brace is a legal template");
    let diagnostic = Diagnostic::error("unknown escape")
        .with_code("E0075")
        .with_args(vec![
            DiagnosticArg::new("escape", "\\x"),
            DiagnosticArg::new("name", "hex_escape"),
        ]);

    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("doubled brace renders without error")
        .expect("E0075 template row");
    assert!(
        rendered.message.contains("u{...}"),
        "doubled brace renders one literal brace: {:?}",
        rendered.message
    );
    assert!(
        !rendered.message.contains("missing placeholder"),
        "literal brace is not a missing placeholder: {:?}",
        rendered.message
    );
    // A normal placeholder after the escape still resolves.
    assert!(
        rendered.message.contains("hex_escape"),
        "placeholder after the escape still resolves: {:?}",
        rendered.message
    );
    assert_eq!(
        rendered.help.as_deref(),
        Some("replace \\x with u{...}"),
        "help escapes the same way"
    );
}

/// The `{{` escape must not swallow real placeholder errors.
#[test]
fn render_with_pack_single_brace_placeholder_behavior_is_unchanged() {
    // A single opening brace with no closing brace stays an error. Validation
    // rejects it at load; if a pack ever reaches the renderer with one, the
    // renderer still reports `UnclosedPlaceholder`.
    let unclosed = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0075]
message = "write u{..."

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    );
    match unclosed {
        Ok(pack) => {
            let diagnostic = Diagnostic::error("unclosed").with_code("E0075");
            assert_eq!(
                pack.render_diagnostic_text(&diagnostic),
                Err(DiagnosticTemplateRenderError::UnclosedPlaceholder {
                    code: "E0075".to_owned(),
                    field: TemplateField::Message,
                }),
                "a single opening brace is still unclosed"
            );
        }
        Err(LocalePackLoadError::Validation(issues)) => assert!(
            issues.contains(&LocalePackIssue::UnclosedTemplatePlaceholder {
                code: "E0075".to_owned(),
                field: TemplateField::Message,
            }),
            "an unclosed single brace must stay a validation error: {issues:?}"
        ),
        Err(err) => panic!("unexpected load error: {err:?}"),
    }

    // A single `{nope}` with no matching arg still reports the missing
    // placeholder rather than rendering a literal brace.
    let missing = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0075]
message = "unknown escape {nope}"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("single-brace placeholder is legal");
    let diagnostic = Diagnostic::error("unknown escape").with_code("E0075");
    assert_eq!(
        missing.render_diagnostic_text(&diagnostic),
        Err(DiagnosticTemplateRenderError::MissingPlaceholder {
            code: "E0075".to_owned(),
            field: TemplateField::Message,
            placeholder: "nope".to_owned(),
        }),
        "a single-brace placeholder without an arg still reports missing"
    );
}

/// Every diagnostic has a dedicated flat code row; E0079 carries the homoglyph
/// did-you-mean prose directly without a nested `.issues` subtable.
#[test]
fn render_with_pack_uses_flat_row_when_present() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0076]
message = "unexpected character"
help = "remove the character"

[diagnostics.E0079]
message = "unexpected character: '{char}'; did you mean '{suggestion}'?"
help = "replace '{char}' with the canonical spelling '{suggestion}'"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("pack should validate");
    let diagnostic = Diagnostic::from_id(radix_diagnostics::DiagnosticId::HomoglyphDidYouMean, "unexpected character")
        .with_phase(DiagnosticPhase::Parse)
        .with_args(vec![DiagnosticArg::new("char", "ᵗ"), DiagnosticArg::new("suggestion", "⊺")]);

    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("flat row should render")
        .expect("E0079 template row");
    assert_eq!(rendered.message, "unexpected character: 'ᵗ'; did you mean '⊺'?");
    assert_eq!(rendered.help.as_deref(), Some("replace 'ᵗ' with the canonical spelling '⊺'"));
}

/// A translated pack missing a flat diagnostic row degrades loudly by naming
/// the missing code rather than silently rendering another row.
#[test]
fn render_with_pack_names_missing_flat_row_instead_of_silent_fallback() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "en-test"
fallback = ["en"]

[diagnostics.E0076]
message = "unexpected character"
help = "remove the character"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("pack should validate");
    let diagnostic = Diagnostic::from_id(radix_diagnostics::DiagnosticId::HomoglyphDidYouMean, "unexpected character")
        .with_phase(DiagnosticPhase::Parse)
        .with_args(vec![DiagnosticArg::new("char", "ᵗ"), DiagnosticArg::new("suggestion", "⊺")]);

    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("missing row degrades without error")
        .expect("translated pack missing-row marker");
    assert!(
        rendered.message.contains("E0079"),
        "missing flat row must be named in the rendered message: {:?}",
        rendered.message
    );
    assert!(
        !rendered.message.contains("did you mean"),
        "missing row must not masquerade as homoglyph prose: {:?}",
        rendered.message
    );
}

/// Every installed reader pack carries the E0079 homoglyph did-you-mean row
/// and renders it with the emitted `{char}`/`{suggestion}` facts.
#[test]
fn every_installed_pack_renders_homoglyph_did_you_mean() {
    let diagnostic = Diagnostic::from_id(radix_diagnostics::DiagnosticId::HomoglyphDidYouMean, "unexpected character")
        .with_phase(DiagnosticPhase::Parse)
        .with_args(vec![DiagnosticArg::new("char", "ᵗ"), DiagnosticArg::new("suggestion", "⊺")]);

    for locale in crate::locale::installed_locale_registry().all_ids() {
        let source = std::fs::read_to_string(crate::locale::workspace_locale_pack_path(locale))
            .unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
        let pack = LocalePack::from_toml_str(&source)
            .unwrap_or_else(|err| panic!("installed {locale} pack should parse: {err:?}"));

        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("{locale} E0079 should render: {err:?}"))
            .expect("E0079 template row");
        let has_char = rendered.message.contains("`ᵗ`") || rendered.message.contains("'ᵗ'");
        let has_suggestion = rendered.message.contains("`⊺`") || rendered.message.contains("'⊺'");
        assert!(
            has_char && has_suggestion,
            "{locale} E0079 homoglyph_did_you_mean must name the char and the canonical suggestion: {:?}",
            rendered.message
        );
        assert!(
            !rendered.message.contains("missing row"),
            "{locale} must carry the E0079 row: {:?}",
            rendered.message
        );
    }
}

fn token_pack() -> LocalePack {
    LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[keywords]
functio = "KW_FUNCTIO"

[types]
textus = "TY_TEXTUS"

[diagnostics.E0326]
message = "MSG:{name}:{functio}"
help = "HELP:{textus}"

[llm]
system_prompt_snippet = "emit test Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("test pack should validate")
}

// Renderer-contract: the MIR fragment errors own English prose renderers
// (`message()`); these tests pin how each issue's args substitute into it.
// Moved from the mir fragment tests, where they asserted `.message()` prose.

#[test]
fn fragment_composition_message_carries_cycle_and_expansion() {
    use crate::mir::fragment_composition::{FragmentCompositionError, ISSUE_CYCLE, ISSUE_EXPANSION};
    let cycle_error = FragmentCompositionError {
        issue: ISSUE_CYCLE,
        reason: "cycle",
        span: crate::test_support::test_span(),
        definition_span: None,
        args: vec![DiagnosticArg::new("cycle", "ping → pong → ping")],
    };
    assert_eq!(cycle_error.message(), "nucleum fragment call cycle: ping → pong → ping");

    let expansion_error = FragmentCompositionError {
        issue: ISSUE_EXPANSION,
        reason: "depth",
        span: crate::test_support::test_span(),
        definition_span: None,
        args: vec![
            DiagnosticArg::new("kind", "depth"),
            DiagnosticArg::new("observed", "17"),
            DiagnosticArg::new("limit", "16"),
            DiagnosticArg::new("chain", "k → a → b"),
        ],
    };
    assert_eq!(
        expansion_error.message(),
        "nucleum fragment expansion exceeds depth limit 16 (observed 17) along k → a → b"
    );
}

#[test]
fn fragment_instantiation_message_carries_type_and_call_site_context() {
    use crate::mir::fragment_instantiation::{FragmentInstantiationError, ISSUE_CONTEXT, ISSUE_TYPE};
    let type_error = FragmentInstantiationError {
        issue: ISSUE_TYPE,
        reason: "argument",
        span: crate::test_support::test_span(),
        definition_span: None,
        args: vec![
            DiagnosticArg::new("expected", "f32"),
            DiagnosticArg::new("actual", "u32"),
        ],
    };
    assert_eq!(type_error.message(), "@ nucleum fragment argument has type u32, expected f32");

    let context_error = FragmentInstantiationError {
        issue: ISSUE_CONTEXT,
        reason: "nested_dispatch",
        span: crate::test_support::test_span(),
        definition_span: None,
        args: vec![DiagnosticArg::new("caller", "entry")],
    };
    assert_eq!(context_error.message(), "@ nucleum cannot call another @ nucleum entry");

    let definition = FragmentInstantiationError {
        issue: ISSUE_CONTEXT,
        reason: "host_callable",
        span: crate::test_support::test_span(),
        definition_span: None,
        args: Vec::new(),
    };
    assert_eq!(
        definition.message(),
        "@ nucleum fragment cannot call a host function or other non-device-safe callable"
    );
    let instantiation = FragmentInstantiationError {
        issue: ISSUE_CONTEXT,
        reason: "host_callable",
        span: crate::test_support::test_span(),
        definition_span: None,
        args: vec![DiagnosticArg::new("caller", "host")],
    };
    assert_eq!(instantiation.message(), "host code cannot call an @ nucleum fragment");
}

#[test]
fn mixed_script_advisory_renders_prose_in_every_installed_pack() {
    let source = "let _ аdd ← 1\n";
    // Registry-direct on purpose: the advisory is identified the same way under
    // every pack; only its rendered prose varies below.
    let advisory = crate::lexer::lex(source)
        .mixed_script_advisories
        .first()
        .expect("mixed-script advisory")
        .clone();
    let diagnostic = super::super::convert::convert_from_mixed_script_advisory("advisory.fab", source, &advisory);

    for locale in crate::locale::installed_locale_registry().all_ids() {
        let path = crate::locale::workspace_locale_pack_path(locale);
        let pack = LocalePack::from_toml_path(path)
            .unwrap_or_else(|err| panic!("installed {locale} pack should load: {err:?}"));
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("render should not error")
            .unwrap_or_else(|| panic!("{locale} pack must own a LOCALE004 prose row"));
        assert!(
            rendered.message.contains("аdd"),
            "{locale} prose must substitute the identifier: {}",
            rendered.message
        );
    }
}

#[test]
fn extrema_retirement_templates_render_both_glyphs_in_all_locales() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
            .unwrap_or_else(|err| panic!("{locale}: {err}"));
        assert!(
            pack.diagnostics
                .contains_key(radix_diagnostics::DiagnosticId::ExtremaGlyphRetired.code())
        );
        for (glyph, replacement) in [("⤒", "⊔"), ("⤓", "⊓")] {
            let diagnostic =
                radix_diagnostics::Diagnostic::from_id_bridged(radix_diagnostics::DiagnosticId::ExtremaGlyphRetired)
                    .with_arg("glyph", glyph)
                    .with_arg("replacement", replacement);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("valid template")
                .expect("ExtremaGlyphRetired row");
            assert!(rendered.message.contains(glyph), "{locale}: {}", rendered.message);
            assert!(rendered.message.contains(replacement), "{locale}: {}", rendered.message);
            let help = rendered.help.expect("migration help");
            assert!(help.contains(glyph) && help.contains(replacement), "{locale}: {help}");
        }
    }
}

#[test]
fn diagnostic_json_omits_empty_fixes_and_roundtrips_populated_fixes() {
    let without_fixes = Diagnostic::warning("deprecated")
        .with_phase(DiagnosticPhase::Analysis)
        .with_file("main.fab")
        .with_span(Span::new(3, 6));
    let raw_without = serde_json::to_value(&without_fixes).expect("serialize diagnostic without fixes");
    assert!(
        raw_without.get("fixes").is_none(),
        "empty fixes must be omitted from JSON for backward compatibility: {raw_without}"
    );

    // `Diagnostic` carries `&'static str` code/arg keys (`Deserialize<'static>`),
    // so deserialize directly from `'static` JSON payloads to verify both legacy
    // records (absent `fixes`) and populated records.
    let legacy_json = r#"{"severity":"Warning","phase":"Analysis","message":"deprecated","code":null,"error_kind":null,"args":[],"file":"main.fab","span":{"start":3,"end":6},"line":null,"source_line":null,"help":null}"#;
    let decoded_legacy: Diagnostic = serde_json::from_str(legacy_json).expect("deserialize legacy diagnostic JSON");
    assert!(decoded_legacy.fixes.is_empty());

    let fix = super::super::DiagnosticFix::new(
        super::super::FixApplicability::MachineApplicable,
        vec![super::super::TextEdit::new(Span::new(3, 6), "batch")],
    );
    let with_fixes = without_fixes.with_fix(fix.clone());
    let raw_with = serde_json::to_value(&with_fixes).expect("serialize diagnostic with fixes");
    assert_eq!(raw_with["fixes"][0]["applicability"], "MachineApplicable");
    assert_eq!(raw_with["fixes"][0]["edits"][0]["span"]["start"], 3);
    assert_eq!(raw_with["fixes"][0]["edits"][0]["span"]["end"], 6);
    assert_eq!(raw_with["fixes"][0]["edits"][0]["replacement"], "batch");

    let decoded_fixes: Vec<super::super::DiagnosticFix> =
        serde_json::from_value(raw_with["fixes"].clone()).expect("deserialize fixes array");
    assert_eq!(decoded_fixes, vec![fix.clone()]);

    let with_fixes_json = r#"{"severity":"Warning","phase":"Analysis","message":"deprecated","code":null,"error_kind":null,"args":[],"file":"main.fab","span":{"start":3,"end":6},"line":null,"source_line":null,"help":null,"fixes":[{"applicability":"MachineApplicable","edits":[{"span":{"start":3,"end":6},"replacement":"batch"}]}]}"#;
    let decoded_with_fixes: Diagnostic =
        serde_json::from_str(with_fixes_json).expect("deserialize diagnostic with fixes");
    assert_eq!(decoded_with_fixes.fixes, vec![fix]);
}

#[test]
fn expanded_render_shows_sanitized_fixes_while_compact_plain_omits_them() {
    let diag = Diagnostic::warning("deprecated spelling")
        .with_phase(DiagnosticPhase::Lex)
        .with_code("WARN041")
        .with_file("main.fab")
        .with_span(Span::new(3, 6))
        .with_source_line("do all { }")
        .with_fix(super::super::DiagnosticFix::new(
            super::super::FixApplicability::MachineApplicable,
            vec![super::super::TextEdit::new(Span::new(3, 6), "batch\u{202E}\x1b")],
        ))
        .with_fix(super::super::DiagnosticFix::machine_applicable(Vec::new()));

    let compact = render_plain(&diag);
    assert!(
        !compact.contains("fix ("),
        "compact plain output must stay terse without fix lines: {compact}"
    );

    let expanded = render_expanded(&diag);
    assert!(
        expanded.contains("fix (machine-applicable): 3..6 => `batchU+202EU+001B`"),
        "expanded output must include sanitized fix preview and skip empty fixes: {expanded}"
    );
    assert_eq!(
        expanded.matches("fix (").count(),
        1,
        "empty fix must not emit an empty fix line: {expanded}"
    );

    let pretty =
        render_one_text(&diag, &[("main.fab".to_owned(), "do all { }".to_owned())], None).expect("render pretty");
    assert!(
        !pretty.contains("fix ("),
        "compact pack-less coded pretty report omits prose and fix previews: {pretty}"
    );

    let uncoded = Diagnostic::warning("deprecated spelling")
        .with_phase(DiagnosticPhase::Tool)
        .with_file("main.fab")
        .with_span(Span::new(3, 6))
        .with_fix(super::super::DiagnosticFix::single(
            super::super::FixApplicability::MaybeIncorrect,
            Span::new(3, 6),
            "batch",
        ));
    let pretty_uncoded = render_one_text(&uncoded, &[("main.fab".to_owned(), "do all { }".to_owned())], None)
        .expect("render pretty uncoded");
    assert!(
        pretty_uncoded.contains("fix (maybe-incorrect): 3..6 => `batch`"),
        "pretty prose report includes fix note: {pretty_uncoded}"
    );
}

#[test]
fn flat_codes_resolve_directly_in_locale_pack_and_renderers_without_issue_arg() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "en-flat-test"
fallback = ["en"]

[diagnostics.E0001]
message = "kernel `{function}` has no caller"
help = "export `{function}` or call it from the same unit"

[diagnostics.W0001]
message = "did you mean `{suggestion}` instead of `{spelling}`"

[diagnostics.I0001]
message = "kernel `{kernel}` runs serialized on {device}"

[llm]
system_prompt_snippet = "emit test Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("flat pack should validate");

    // Flat error carrying a stale `issue` arg must resolve `[diagnostics.E0001]` directly
    // without appending `:issue` or `[locale pack missing row: ...]`.
    let err_diag = Diagnostic::from_id(super::super::DiagnosticId::KernelOrphanedAnnotation, "raw fallback")
        .with_phase(DiagnosticPhase::Analysis)
        .with_file("main.fab")
        .with_span(Span::new(0, 6))
        .with_arg("function", "step")
        .with_arg("issue", "nucleum_orphaned_annotation");

    let rendered = pack
        .render_diagnostic_text(&err_diag)
        .expect("flat E0001 renders")
        .expect("E0001 row present");
    assert_eq!(rendered.message, "kernel `step` has no caller");
    assert_eq!(rendered.help.as_deref(), Some("export `step` or call it from the same unit"));

    let plain_compact = render_plain(&err_diag);
    assert_eq!(plain_compact, "error[E0001]: main.fab:0");

    let plain_localized = render_plain_with_pack(&err_diag, &pack).expect("plain localized");
    assert_eq!(
        plain_localized,
        "error[E0001]: main.fab:0: kernel `step` has no caller\n  = help: export `step` or call it from the same unit"
    );

    let expanded_localized = render_expanded_with_pack(&err_diag, &pack).expect("expanded localized");
    assert!(expanded_localized.starts_with("error[E0001] analysis main.fab\n"));
    assert!(expanded_localized.contains("message: kernel `step` has no caller"));

    // A diagnostic carrying only `diagnostic_id` (no explicit `code`) renders identically.
    let warn_id_only = Diagnostic::warning("raw")
        .with_id(super::super::DiagnosticId::LocaleKeywordSuggestion)
        .with_phase(DiagnosticPhase::Tool)
        .with_file("main.fab")
        .with_arg("spelling", "funtion")
        .with_arg("suggestion", "fn");
    assert_eq!(render_plain(&warn_id_only), "warning[W0001]: main.fab");
    assert_eq!(
        render_plain_with_pack(&warn_id_only, &pack).expect("warn localized"),
        "warning[W0001]: main.fab: did you mean `fn` instead of `funtion`"
    );

    // Info diagnostic resolves `[diagnostics.I0001]` directly.
    let info_diag = Diagnostic::from_id(super::super::DiagnosticId::KernelSerializedOnDevice, "raw")
        .with_phase(DiagnosticPhase::Codegen)
        .with_file("main.fab")
        .with_arg("kernel", "matmul")
        .with_arg("device", "cpu");
    assert_eq!(render_plain(&info_diag), "info[I0001]: main.fab");
    assert_eq!(
        render_plain_with_pack(&info_diag, &pack).expect("info localized"),
        "info[I0001]: main.fab: kernel `matmul` runs serialized on cpu"
    );

    assert!(super::super::is_known_diagnostic_code("E0001"));
    assert!(super::super::is_known_diagnostic_code("W0001"));
    assert!(super::super::is_known_diagnostic_code("I0001"));
    assert!(!super::super::is_known_diagnostic_code("E9999"));
}

#[test]
fn flattened_pack_preserves_diagnostic_prose_when_flat_row_is_absent() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "ar-test"

[diagnostics.E0326]
message = "name absent"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("flattened pack should load");

    let diagnostic = Diagnostic::error("inferred constructor requires an expected type")
        .with_bridged_id(super::super::DiagnosticId::InferredConstructorNoExpectedType)
        .with_file("main.fab")
        .with_help("add a type annotation");
    let flat_code = super::super::DiagnosticId::InferredConstructorNoExpectedType.code();

    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("missing flat row should not fail rendering")
        .expect("flattened pack must preserve diagnostic prose when a flat row is absent");
    assert_eq!(
        rendered.message,
        format!("inferred constructor requires an expected type [locale pack missing row: {flat_code}]")
    );
    assert_eq!(rendered.help.as_deref(), Some("add a type annotation"));

    let plain = render_plain_with_pack(&diagnostic, &pack).expect("plain render with missing flat row");
    assert!(
        plain.contains(&format!(
            "inferred constructor requires an expected type [locale pack missing row: {flat_code}]"
        )),
        "{plain}"
    );
    assert!(plain.contains("add a type annotation"), "{plain}");
}

#[test]
fn device_unsupported_detail_renders_in_reader_packs() {
    let reason = "kernel `k11` cannot launch through KIR: i64 add";
    let diagnostic =
        Diagnostic::from_id_bridged_with_message(radix_diagnostics::DiagnosticId::PackageBuildFailed, reason)
            .with_arg("issue", "E_DEVICE_UNSUPPORTED")
            .with_arg("code", "E_DEVICE_UNSUPPORTED")
            .with_arg("detail", reason);
    assert_eq!(diagnostic.effective_code(), Some("E0478"));
    for locale in ["en", "la"] {
        let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale)).expect("reader pack");
        let rendered = render_plain_with_pack(&diagnostic, &pack).expect("render refusal");
        assert!(rendered.contains(reason), "{locale}: {rendered}");
        assert!(!rendered.contains("missing placeholder"), "{locale}: {rendered}");
    }
}

#[test]
fn device_descriptor_invalid_preserves_specific_message_with_and_without_pack() {
    let detail = "device program constructor: kernel `wide` ABI synthesis failed: unsupported scalar i128";
    let diagnostic =
        Diagnostic::from_id_bridged_with_message(radix_diagnostics::DiagnosticId::DeviceDescriptorInvalid, detail)
            .with_file("wide.fab");
    assert_eq!(diagnostic.effective_code(), Some("E1747"));

    let plain = render_plain(&diagnostic);
    assert!(plain.contains("error[E1747]: wide.fab:"), "{plain}");
    assert!(plain.contains(detail), "{plain}");

    let expanded = render_expanded(&diagnostic);
    assert!(expanded.contains(&format!("message: {detail}")), "{expanded}");

    for locale in ["en", "la"] {
        let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale)).expect("reader pack");
        let plain_pack = render_plain_with_pack(&diagnostic, &pack).expect("plain with pack");
        assert!(plain_pack.contains(detail), "{locale}: {plain_pack}");
        let expanded_pack = render_expanded_with_pack(&diagnostic, &pack).expect("expanded with pack");
        assert!(
            expanded_pack.contains(&format!("message: {detail}")),
            "{locale}: {expanded_pack}"
        );
    }
}

#[test]
fn snippet_isolation_depends_on_output_destination() {
    let diagnostic = Diagnostic::error("bad token")
        .with_file("bidi.fab")
        .with_source_line("אב \u{1B}[31m \u{1} \u{2068}x\u{2069}");
    for interactive in [false, true] {
        let plain = super::render_plain_text(&diagnostic, None, interactive).unwrap();
        let expanded = super::render_expanded_text(&diagnostic, None, interactive).unwrap();
        let batch = super::render_expanded_diagnostics_text(std::slice::from_ref(&diagnostic), interactive);
        assert_eq!(batch, expanded);
        let snippet = "אב U+001B[31m U+0001 U+2068xU+2069";
        let expected = if interactive {
            format!("\u{2068}{snippet}\u{2069}")
        } else {
            snippet.to_owned()
        };
        assert!(plain.contains(&format!("\n  | {expected}")), "{plain:?}");
        assert!(expanded.contains(&format!("\nsource: {expected}")), "{expanded:?}");
        assert_eq!(plain.matches('\u{2068}').count(), usize::from(interactive));
        assert_eq!(expanded.matches('\u{2069}').count(), usize::from(interactive));
    }
}

#[test]
fn en_combined_binding_introducers_render_declaration_guidance() {
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).expect("English pack");
    let source = "fn f() { let mut bool loud ← false }";
    let parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    let error = parsed
        .errors
        .iter()
        .find(|err| err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::CombinedBindingIntroducers))
        .expect("combined declaration diagnostic");
    let diagnostic = crate::diagnostics::from_parse_error("input.fab", source, error);
    let help = pack
        .render_diagnostic_text(&diagnostic)
        .expect("render")
        .expect("template")
        .help
        .expect("help");
    assert!(help.contains("do not combine `let mut`"), "{help}");
    assert!(help.contains("`mut T x`"), "{help}");
    assert!(!help.contains("iteration"), "{help}");
}

#[test]
fn en_newcomer_import_and_logical_operator_guidance() {
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).expect("English pack");
    for source in [
        "import from \"./eval\" let eval, parse",
        "import from \"norma:console\" { print }",
    ] {
        let parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
        let error = parsed
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ImportSelectiveBracesRequired))
            .expect("import diagnostic");
        let diagnostic = crate::diagnostics::from_parse_error("input.fab", source, error);
        let rendered = render_plain_with_pack(&diagnostic, &pack).expect("render");
        assert!(rendered.contains("let { eval, parse }"), "{rendered}");
    }
    for (op, word) in [("&&", "and"), ("||", "or")] {
        let source = format!("if a {op} b {{ }}");
        let lexed = radix_lexer::lex_with_locale_pack(&source, &pack);
        let error = lexed
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnexpectedCharacter))
            .expect("operator diagnostic");
        let diagnostic = crate::diagnostics::from_lex_error("input.fab", &source, error);
        let rendered = render_plain_with_pack(&diagnostic, &pack).expect("render");
        assert!(rendered.contains(&format!("`{word}`")), "{rendered}");
        assert!(rendered.contains(op), "{rendered}");
    }
}

#[test]
fn selective_import_guidance_uses_each_reader_surface() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale)).expect("pack");
        let import = &pack.keywords["importa"].canonical;
        let from = &pack.keywords["ex"].canonical;
        let binding = &pack.keywords["sit"].canonical;
        let source = format!("{import} {from} \"./eval\" {binding} eval, parse");
        let parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
        let error = parsed
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ImportSelectiveBracesRequired))
            .unwrap_or_else(|| panic!("{locale}: {:?}", parsed.errors));
        let diagnostic = crate::diagnostics::from_parse_error("input.fab", &source, error);
        let rendered = render_plain_with_pack(&diagnostic, &pack).expect("render");
        assert!(
            rendered.contains(&format!("{import} {from} \"./eval\" {binding} {{ eval, parse }}")),
            "{locale}: {rendered}"
        );
    }
}

#[test]
fn en_map_lookup_error_default_and_coalesce_guidance() {
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).expect("English pack");

    let index_default = "main {\n    mut map<string, int> m ← empty\n    let signed n ← m[\"a\"] ⊥ 0\n}\n";
    let parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(index_default, &pack));
    let error = parsed
        .errors
        .iter()
        .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::DefaultRequiresFailable))
        .expect("E0394 on m[\"a\"] ⊥ 0");
    let diagnostic = crate::diagnostics::from_parse_error("input.fab", index_default, error);
    let rendered = render_plain_with_pack(&diagnostic, &pack).expect("render E0394");
    assert!(rendered.contains(".get(k) coalesce default"), "{rendered}");

    let get_default = "main {\n    mut map<string, int> m ← empty\n    let signed ∪ none n ← m.get(\"a\") ⊥ 0\n}\n";
    let mut parsed_get = radix_parser::parse(radix_lexer::lex_with_locale_pack(get_default, &pack));
    let program_get = parsed_get.program.expect("program");
    let mut config = crate::semantic::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack.clone());
    let analyzed = crate::semantic::analyze(&program_get, &config, &mut parsed_get.interner);
    let diag = analyzed
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::CallDefaultOnInfallibleCall))
        .expect("E1115 on m.get(\"a\") ⊥ 0");
    let diagnostic = crate::diagnostics::from_semantic_error("input.fab", get_default, diag);
    let rendered = render_plain_with_pack(&diagnostic, &pack).expect("render E1115");
    assert!(rendered.contains("coalesce default"), "{rendered}");

    let index_coalesce = "main {\n    mut map<string, int> m ← empty\n    let signed n ← m[\"a\"] coalesce 0\n}\n";
    let mut parsed_idx = radix_parser::parse(radix_lexer::lex_with_locale_pack(index_coalesce, &pack));
    let program_idx = parsed_idx.program.expect("program");
    let analyzed = crate::semantic::analyze(&program_idx, &config, &mut parsed_idx.interner);
    let diag = analyzed
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::CoalesceOnBracketIndex))
        .expect("E1870 on m[\"a\"] coalesce 0");
    let diagnostic = crate::diagnostics::from_semantic_error("input.fab", index_coalesce, diag);
    let rendered = render_plain_with_pack(&diagnostic, &pack).expect("render E1870");
    assert!(rendered.contains("x.get(k) coalesce default"), "{rendered}");
}

#[test]
fn retired_norma_math_rendering_includes_migration_help() {
    let diagnostic = crate::program::compile::norma_math_retired_diagnostic(std::path::Path::new("test.fab"));
    for locale in ["en", "la"] {
        let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale)).unwrap();
        let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        let help = rendered.help.expect("migration help");
        assert!(help.contains("x.sin()"), "{locale}: {help}");
        assert!(help.contains('π'), "{locale}: {help}");
    }
}

#[test]
fn wrong_locale_keyword_renders_authored_token_and_expected_spelling() {
    let en = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).expect("en pack");
    let la = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la")).expect("la pack");
    let fr = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("fr")).expect("fr pack");

    let en_source = "functio f() → signed { return 1 }\n";
    let parsed_en = radix_parser::parse(radix_lexer::lex_with_locale_pack(en_source, &en));
    let error_en = parsed_en
        .errors
        .iter()
        .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword))
        .expect("E0411 on Latin functio in en");
    let diag_en = crate::diagnostics::from_parse_error("repro.fab", en_source, error_en);

    let plain_en = render_plain_with_pack(&diag_en, &en).expect("plain E0411 in en");
    assert!(
        plain_en.contains("error[E0411]: repro.fab:1: keyword `functio` is not declared on this reader surface"),
        "{plain_en}"
    );
    assert!(
        plain_en.contains("= help: use `fn` for this file's reader locale"),
        "{plain_en}"
    );
    assert!(
        !plain_en.contains("keyword `fn`"),
        "message must not substitute active-pack keyword: {plain_en}"
    );

    let expanded_en = render_expanded_with_pack(&diag_en, &en).expect("expanded E0411 in en");
    assert!(
        expanded_en.contains("message: keyword `functio` is not declared on this reader surface"),
        "{expanded_en}"
    );
    assert!(
        expanded_en.contains("help: use `fn` for this file's reader locale"),
        "{expanded_en}"
    );

    // Cross-locale rendering (`en` file rendered through `fr` diagnostics pack)
    // must keep authored `functio` verbatim rather than projecting it to `fonction`.
    let plain_fr = render_plain_with_pack(&diag_en, &fr).expect("plain E0411 in fr");
    assert!(plain_fr.contains("`functio`"), "{plain_fr}");
    assert!(
        !plain_fr.contains("`fonction`"),
        "cross-locale rendering must not rewrite authored token: {plain_fr}"
    );
    assert!(plain_fr.contains("`fn`"), "{plain_fr}");

    // Symmetric check in `la`: foreign English keyword stays verbatim in message
    // while help suggests the Latin spelling.
    let la_source = "@ cli { nomen = false }\nfunctio probe() {}\n";
    let parsed_la = radix_parser::parse(radix_lexer::lex_with_locale_pack(la_source, &la));
    let error_la = parsed_la
        .errors
        .iter()
        .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword))
        .expect("E0411 on English false in la");
    let diag_la = crate::diagnostics::from_parse_error("repro_la.fab", la_source, error_la);

    let plain_la = render_plain_with_pack(&diag_la, &la).expect("plain E0411 in la");
    assert!(
        plain_la.contains("vocabulum `false` in hac superficie lectoris declaratum non est"),
        "{plain_la}"
    );
    assert!(
        plain_la.contains("= help: utere `falsum` pro lingua lectoris huius fasciculi"),
        "{plain_la}"
    );
}

#[test]
fn trojan_source_bidi_controls_locate_source_and_render_readably() {
    let en = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).expect("en pack");
    let la = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la")).expect("la pack");

    let source = "+++\nlocale = \"en\"\n+++\n# check \u{202E}hidden\nmain {\n    let string s ← \"a\u{2066}b\u{2069}\"\n    print s\n}\n";
    let result = crate::services::check_diagnostics_for_source("trojan.fab", source, false);
    assert!(!result.success, "BiDi controls must fail check");

    let bidi_diags: Vec<&Diagnostic> = result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::BidiControlCharacter))
        .collect();
    assert_eq!(bidi_diags.len(), 3, "{:?}", result.diagnostics);

    let peeled = crate::driver::peel_raw_source("trojan.fab", source)
        .expect("peel frontmatter")
        .body;
    let sources = vec![("trojan.fab".to_owned(), peeled.to_owned())];
    let expected_codes = ["U+202E", "U+2066", "U+2069"];
    let raw_controls = ['\u{202E}', '\u{2066}', '\u{2069}'];

    for (diag, expected) in bidi_diags.iter().zip(expected_codes) {
        assert_eq!(diag.severity, Severity::Error);
        assert!(diag.span.is_some(), "diagnostic must locate offending control");
        assert!(
            diag.args
                .iter()
                .any(|arg| arg.name == "char" && arg.value == expected),
            "{:?}",
            diag.args
        );

        for pack in [&en, &la] {
            let plain = render_plain_with_pack(diag, pack).expect("plain render");
            let expanded = render_expanded_with_pack(diag, pack).expect("expanded render");
            let pretty = render_one_text(diag, &sources, Some(pack)).expect("ariadne render");

            for rendered in [&plain, &expanded, &pretty] {
                assert!(
                    rendered.contains("E1887") && rendered.contains(expected),
                    "expected E1887 and {expected} in:\n{rendered}"
                );
                for raw in raw_controls {
                    assert!(
                        !rendered.contains(raw),
                        "raw BiDi control U+{:04X} leaked into rendered output:\n{rendered:?}",
                        raw as u32
                    );
                }
            }
        }
    }
}

#[test]
fn confusable_identifier_warning_renders_and_remains_independent_of_mixed_script() {
    let en = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).expect("en pack");
    let la = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la")).expect("la pack");

    // Case 1: two single-script confusable identifiers (`cope` vs Cyrillic `соре`) in one scope.
    let confusable_src = "+++\nlocale = \"en\"\n+++\nmain {\n    let signed cope ← 1\n    let signed соре ← 2\n    print cope + соре\n}\n";
    let res = crate::services::check_diagnostics_for_source("confusable_scope.fab", confusable_src, false);
    assert!(res.success, "W0067 must remain advisory: {:?}", res.diagnostics);
    assert!(
        !res.diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::MixedScriptIdentifier)),
        "single-script identifiers must not trigger W0003: {:?}",
        res.diagnostics
    );
    let w0067: Vec<&Diagnostic> = res
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConfusableIdentifier))
        .collect();
    assert_eq!(w0067.len(), 1, "{:?}", res.diagnostics);
    assert_eq!(w0067[0].severity, Severity::Warning);
    assert!(
        w0067[0]
            .args
            .iter()
            .any(|arg| arg.name == "identifier" && arg.value == "соре")
    );
    assert!(
        w0067[0]
            .args
            .iter()
            .any(|arg| arg.name == "existing" && arg.value == "cope")
    );

    let plain_en = render_plain_with_pack(w0067[0], &en).expect("en render");
    let plain_la = render_plain_with_pack(w0067[0], &la).expect("la render");
    assert!(
        plain_en.contains("warning[W0067]") && plain_en.contains("`соре`") && plain_en.contains("`cope`"),
        "{plain_en}"
    );
    assert!(
        plain_la.contains("warning[W0067]") && plain_la.contains("`соре`") && plain_la.contains("`cope`"),
        "{plain_la}"
    );

    // Case 2: one mixed-script identifier used twice triggers W0003 only, not W0067.
    let mixed_only_src =
        "+++\nlocale = \"en\"\n+++\nfn аdd(signed n) → signed {\n    return n + 1\n}\nmain {\n    print аdd(41)\n}\n";
    let mixed_res = crate::services::check_diagnostics_for_source("mixed_only.fab", mixed_only_src, false);
    assert!(mixed_res.success, "{:?}", mixed_res.diagnostics);
    assert!(
        mixed_res
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::MixedScriptIdentifier)),
        "mixed-script identifier should still emit W0003"
    );
    assert!(
        !mixed_res
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConfusableIdentifier)),
        "repeated identical mixed-script identifier must not emit W0067: {:?}",
        mixed_res.diagnostics
    );
}

#[test]
fn air_purity_diagnostics_cite_canonical_faber_lane_syntax_across_locales() {
    let cases = [
        (
            "air_expr_stmt.fab",
            "+++\nlocale = \"en\"\n+++\n@ faber { lane = \"air\" }\nfn f(f32 x) → f32 {\n    x + 1.0\n    return x\n}\n",
            radix_diagnostics::DiagnosticId::ExpressionStatement,
            "E1595",
        ),
        (
            "air_mut_binding.fab",
            "+++\nlocale = \"en\"\n+++\n@ faber { lane = \"air\" }\nfn f(f32 x) → f32 {\n    mut f32 y ← x\n    return y\n}\n",
            radix_diagnostics::DiagnosticId::MutableMut,
            "E1608",
        ),
        (
            "air_non_air_call.fab",
            "+++\nlocale = \"en\"\n+++\nfn host_helper(f32 x) → f32 {\n    return x\n}\n@ faber { lane = \"air\" }\nfn f(f32 x) → f32 {\n    return host_helper(x)\n}\n",
            radix_diagnostics::DiagnosticId::NotAirCall,
            "E1610",
        ),
    ];

    let packs: Vec<(&str, LocalePack)> = crate::locale::installed_locale_registry()
        .all_ids()
        .into_iter()
        .map(|locale| {
            let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
                .unwrap_or_else(|err| panic!("failed to load {locale} pack: {err:?}"));
            (locale, pack)
        })
        .collect();

    for (file, source, expected_id, expected_code) in cases {
        let res = crate::services::check_diagnostics_for_source(file, source, false);
        assert!(
            !res.diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::RadixAnnotationDeprecated)),
            "{file}: canonical @ faber must not emit I0010: {:?}",
            res.diagnostics
        );
        let diag = res
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(expected_id))
            .unwrap_or_else(|| panic!("{file}: expected {expected_code}, got {:?}", res.diagnostics));

        for (locale, pack) in &packs {
            let rendered = render_expanded_with_pack(diag, pack)
                .unwrap_or_else(|err| panic!("{file} ({locale}): render failed: {err:?}"));
            assert!(
                rendered.contains(expected_code),
                "{file} ({locale}): missing {expected_code} in:\n{rendered}"
            );
            assert!(
                rendered.contains("@ faber { lane = \"air\" }"),
                "{file} ({locale}): expected canonical `@ faber {{ lane = \"air\" }}` in:\n{rendered}"
            );
            assert!(
                !rendered.contains("@ radix") && !rendered.contains("{{") && !rendered.contains("}}"),
                "{file} ({locale}): unexpected legacy prefix or raw brace escape in:\n{rendered}"
            );
        }
    }
}

#[test]
fn braced_faber_typus_diagnostic_renders_canonical_faber_help_across_locales() {
    let source =
        "+++\nlocale = \"en\"\n+++\n@ faber { param = T }\nfn load<T>(T value) → T {\n    return value\n}\nmain {}\n";
    let res = crate::services::check_diagnostics_for_source("faber_typus_empty.fab", source, false);
    let diag = res
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::SemanticEmptyRadixTypeDomain))
        .unwrap_or_else(|| panic!("expected E1466, got {:?}", res.diagnostics));

    let repair = &diag
        .args
        .iter()
        .find(|arg| arg.name == "radix_typus_braced")
        .expect("E1466 must carry the braced example")
        .value;
    for (reader, fixture) in [
        ("en", source),
        (
            "la",
            "+++\nlocale = \"la\"\n+++\n@ faber { param = T }\nfunctio load<T>(T value) → T {\n    redde value\n}\nincipit {}\n",
        ),
    ] {
        let original = crate::services::check_diagnostics_for_source("faber_typus_empty.fab", fixture, false);
        let original_diag = original
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::SemanticEmptyRadixTypeDomain))
            .unwrap_or_else(|| panic!("{reader}: expected E1466, got {:?}", original.diagnostics));
        let emitted = &original_diag
            .args
            .iter()
            .find(|arg| arg.name == "radix_typus_braced")
            .expect("E1466 must carry the braced example")
            .value;
        assert_eq!(emitted, repair);
        let repaired = fixture.replacen("@ faber { param = T }", emitted, 1);
        let result = crate::services::check_diagnostics_for_source("faber_typus_empty.fab", &repaired, false);
        assert!(
            !result
                .diagnostics
                .iter()
                .any(|d| d.severity == Severity::Error),
            "{reader}: emitted repair failed: {:?}",
            result.diagnostics
        );
    }

    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
            .unwrap_or_else(|err| panic!("failed to load {locale} pack: {err:?}"));
        let rendered =
            render_expanded_with_pack(diag, &pack).unwrap_or_else(|err| panic!("{locale}: render failed: {err:?}"));
        assert!(
            rendered.contains("@ faber { param = T, allowed = i32 }"),
            "{locale}: expected canonical braced `@ faber` example in:\n{rendered}"
        );
        assert!(
            !rendered.contains("@ radix"),
            "{locale}: unexpected deprecated `@ radix` in:\n{rendered}"
        );
    }
}

#[test]
fn unknown_contract_role_advice_across_locales() {
    let source = "+++\nlocale = \"en\"\n+++\n@ faber contract \"close\"\ninterface Closable {\n    fn close() → bool ⇥ string\n}\nmain {}\n";
    let result = crate::services::check_diagnostics_for_source("contract_role.fab", source, false);
    let diag = result
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::RadixContractUnknownRole))
        .unwrap_or_else(|| panic!("expected E1490, got {:?}", result.diagnostics));

    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
            .unwrap_or_else(|err| panic!("failed to load {locale} pack: {err:?}"));
        let template = &pack.diagnostics["E1490"];
        assert!(!template.message.contains("ordering"), "{locale}: {}", template.message);
        let rendered =
            render_expanded_with_pack(diag, &pack).unwrap_or_else(|err| panic!("{locale}: render failed: {err:?}"));
        for expected in ["E1490", "`close`", "@ faber contract", "ordering", "closing", "sinking"] {
            assert!(rendered.contains(expected), "{locale}: missing {expected} in {rendered}");
        }
    }

    let corrected = source.replace("contract \"close\"", "contract \"closing\"");
    let result = crate::services::check_diagnostics_for_source("closing.fab", &corrected, false);
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error),
        "corrected closing contract: {:?}",
        result.diagnostics
    );
}

#[test]
fn locale_packs_only_cite_radix_in_deprecation_diagnostic() {
    let deprecation_code = radix_diagnostics::DiagnosticId::RadixAnnotationDeprecated.code();
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
            .unwrap_or_else(|err| panic!("failed to load {locale} pack: {err:?}"));
        for (code, template) in &pack.diagnostics {
            if code == deprecation_code {
                continue;
            }
            assert!(
                !template.message.contains("@ radix"),
                "{locale} {code}.message still cites deprecated `@ radix`: {}",
                template.message
            );
            if let Some(help) = &template.help {
                assert!(
                    !help.contains("@ radix"),
                    "{locale} {code}.help still cites deprecated `@ radix`: {help}"
                );
            }
        }
    }
}

#[test]
fn ranged_policy_e1765_renders_accurate_supported_targets_without_mir_runner() {
    use crate::codegen::Target;
    use crate::driver::{Config, ModuleCompileRequest, Session};

    let en_pack =
        LocalePack::from_toml_str(include_str!("../../../../locale/en/pack.toml")).expect("English locale pack");

    let compile_for = |target: Target, source: &str| {
        let session = Session::new(Config::default().with_target(target).with_dev_locale_root());
        crate::driver::compile(&session, "<test>", source, ModuleCompileRequest::default())
    };

    let assert_e1765_render =
        |target: Target, source: &str, expected_issue: &str, expected_targets: &str, forbid_c: bool| {
            let result = compile_for(target, source);
            let diag = result
                .diagnostics
                .iter()
                .find(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::CodegenUnsupportedNotYet))
                .unwrap_or_else(|| panic!("{target:?}: expected E1765, got {:?}", result.diagnostics));
            assert!(
                diag.args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == expected_issue),
                "{target:?} error args: {:?}",
                diag.args
            );
            let rendered = render_plain_with_pack(diag, &en_pack).expect("render E1765");
            assert!(
                rendered.contains("error[E1765]") && rendered.contains(expected_targets),
                "{target:?}: {rendered}"
            );
            assert!(
                !rendered.contains("MIR runner") && !rendered.contains("stepper") && !rendered.contains("interpreter"),
                "{target:?}: {rendered}"
            );
            if forbid_c {
                assert!(!rendered.contains("`c`"), "{target:?}: {rendered}");
            }
        };

    let ranged_float_source = r#"+++ toml
locale = "en"
+++ faber
fn clamp_unit(saturating<f64, 0.0 ‥ 1.0> x) → saturating<f64, 0.0 ‥ 1.0> {
    return x
}
main {
    clamp_unit(0.5)
}
"#;
    for target in [Target::HirPython, Target::HirSwift, Target::MirWasm, Target::HirC] {
        assert_e1765_render(
            target,
            ranged_float_source,
            "ranged_policy_target_unsupported_not_yet",
            "supported targets are `clif`, `rust`, `ts`, `go`, and `faber`",
            true,
        );
    }

    let ranged_int_source = r#"+++ toml
locale = "en"
+++ faber
fn clamp_small(saturating<i32, 0 ‥ 10> n) → saturating<i32, 0 ‥ 10> {
    return n
}
main {
    clamp_small(5)
}
"#;
    for target in [Target::HirPython, Target::HirSwift, Target::MirWasm] {
        assert_e1765_render(
            target,
            ranged_int_source,
            "ranged_policy_target_unsupported_not_yet",
            "supported targets are `clif`, `rust`, `ts`, `go`, `c`, `faber`, and `metal`",
            false,
        );
    }

    let witness_source = r#"+++ toml
locale = "en"
+++ faber
fn bound<size A>(trapping<i32, 0 ‥ A> lane) → trapping<i32, 0 ‥ A> {
    return lane
}
main {
    bound<size 4>(1)
}
"#;
    for target in [Target::HirTypeScript, Target::HirC] {
        assert_e1765_render(
            target,
            witness_source,
            "ranged_witness_store_not_built_not_yet",
            "supported targets are `clif`, `rust`, `go`, and `faber`",
            true,
        );
    }

    let ranged_list_source = r#"+++ toml
locale = "en"
+++ faber
fn keep(list<signed, size 1…∞> xs) → list<signed, size 1…∞> {
    return xs
}
main {
}
"#;
    for target in [Target::HirTypeScript, Target::HirC] {
        assert_e1765_render(
            target,
            ranged_list_source,
            "ranged_list_target_unsupported_not_yet",
            "supported targets are `clif`, `rust`, `go`, and `faber`",
            true,
        );
    }
}

#[test]
fn retired_prefix_predicate_renders_reader_spelling() {
    use radix_diagnostics::DiagnosticId;

    let en = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let la = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la")).unwrap();
    for (word, latin, replacement) in [
        ("true", "verum", "value ≡ verum"),
        ("false", "falsum", "value ≡ falsum"),
        ("null", "nulla", "value est nihil"),
    ] {
        for (source_pack, source) in [
            (&en, format!("fn f() {{ {word} x }}")),
            (&la, format!("functio f() {{ {latin} x }}")),
        ] {
            let parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, source_pack));
            let error = parsed
                .errors
                .iter()
                .find(|e| e.diagnostic_id == Some(DiagnosticId::RetiredPrefixPredicate))
                .expect("prefix diagnostic");
            let diagnostic = crate::diagnostics::from_parse_error("input.fab", &source, error);
            assert_eq!(diagnostic.span, Some(error.span));
            let authored = if std::ptr::eq(source_pack, &en) { word } else { latin };
            assert_eq!(&source[error.span.start as usize..error.span.end as usize], authored);
            assert!(
                diagnostic
                    .args
                    .iter()
                    .any(|a| a.name == "predicate" && a.value == latin)
            );
            assert!(
                diagnostic
                    .args
                    .iter()
                    .any(|a| a.name == "replacement" && a.value == replacement)
            );
            let en_text = en.render_diagnostic_text(&diagnostic).unwrap().unwrap();
            assert_eq!(en_text.message, format!("{word} is no longer prefix predicate syntax"));
            assert_eq!(
                en_text.help.as_deref(),
                Some("compare with `≡` for `true` or `false`; use `⊨ none` to test for null")
            );
            let la_text = la.render_diagnostic_text(&diagnostic).unwrap().unwrap();
            assert_eq!(la_text.message, format!("`{latin}` non iam syntaxis praedicati praefixi est"));
            assert_eq!(
                la_text.help.as_deref(),
                Some("compara per `≡` pro `verum` aut `falsum`; utere `⊨ nihil` ad nullitatem probandam")
            );
        }
    }
    for (pack, source) in [(&en, "fn f() { x ≡ true }"), (&la, "functio f() { x ≡ verum }")] {
        let parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, pack));
        assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    }
}

#[test]
fn unindented_postfix_warning_identity_and_locale() {
    let la = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la")).expect("la pack");
    let source = "+++\nlocale = \"en\"\n+++\nmain {\n    let signed n ← [10, 20]\n    [1]\n}\n";
    let result = crate::services::check_diagnostics_for_source("postfix.fab", source, false);
    assert!(result.success, "{:?}", result.diagnostics);
    let warnings: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnindentedPostfixContinuation))
        .collect();
    assert_eq!(warnings.len(), 1, "{:?}", result.diagnostics);
    let warning = warnings[0];
    assert_eq!(warning.code, Some("W0069"));
    assert_eq!(warning.severity, Severity::Warning);
    assert!(
        warning
            .args
            .iter()
            .any(|arg| arg.name == "delimiter" && arg.value == "[")
    );
    let rendered = render_plain_with_pack(warning, &la).expect("la render");
    assert!(rendered.contains("warning[W0069]") && rendered.contains("`[`"), "{rendered}");

    let call_source = "+++\nlocale = \"en\"\n+++\nfn identity(signed n) → signed { return n }\nmain {\n    let signed n ← identity\n    (1)\n}\n";
    let calls = crate::services::check_diagnostics_for_source("call.fab", call_source, false);
    assert!(calls.success, "{:?}", calls.diagnostics);
    let call_warning = calls
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnindentedPostfixContinuation))
        .expect("call warning");
    assert!(
        call_warning
            .args
            .iter()
            .any(|arg| arg.name == "delimiter" && arg.value == "(")
    );

    let annotated = "+++\nlocale = \"en\"\n+++\nmain {\n    let decimal[2] amount ← 1.25 ↦ decimal\n    [2]\n}\n";
    let result = crate::services::check_diagnostics_for_source("annotation.fab", annotated, false);
    assert!(result.success, "{:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnindentedPostfixContinuation)),
        "{:?}",
        result.diagnostics
    );

    let curried = "+++\nlocale = \"en\"\n+++\nmain {\n    let signed n ← missing()\n    (1)\n}\n";
    let result = crate::services::check_diagnostics_for_source("curried.fab", curried, false);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnindentedPostfixContinuation))
    );

    let safe = "+++\nlocale = \"en\"\n+++\nmain {\n    let signed n ← [10, 20]\n        [1]\n    let string s ← \"§\"\n        (n)\n}\n";
    let result = crate::services::check_diagnostics_for_source("indented.fab", safe, false);
    assert!(result.success, "{:?}", result.diagnostics);
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnindentedPostfixContinuation)),
        "{:?}",
        result.diagnostics
    );
}
