use super::*;

/// Analyze trusted, single-file syntax with its original interner for the rust_import example.
/// No frontmatter, package context or source bytes. Blank padding bounds origin spans.
#[doc(hidden)]
pub fn analyze_imported_ast(
    session: &Session,
    program: Program,
    interner: Interner,
) -> Result<AnalyzedModule, Vec<Diagnostic>> {
    let name = "imported.ast.json";
    let padding = " ".repeat(program.span.end as usize);
    let peeled = peel_raw_source(name, &padding).map_err(|e| vec![source_load_diagnostic(name, &e)])?;
    let parsed = ParsedSourceBody {
        body: &padding,
        program,
        interner,
        lex_pack: session.config.locale_pack.clone(),
        edition: session.config.edition,
    };
    analyze_parsed_body(session, name, &peeled, Default::default(), &Default::default(), parsed, vec![])
}

pub(super) fn analyze_parsed_body(
    session: &Session,
    name: &str,
    peeled: &PeeledSource,
    request: AnalyzeRequest,
    admissions: &PackageKernelTemplateAdmissions,
    parsed: ParsedSourceBody<'_>,
    mut diagnostics: Vec<Diagnostic>,
) -> Result<AnalyzedModule, Vec<Diagnostic>> {
    let AnalyzeRequest { cli_program: cli_program_override, contract } = request;
    let ParsedSourceBody { body, mut program, mut interner, lex_pack, edition } = parsed;
    #[cfg(feature = "hir-fhir")]
    let actual_reader_policy = lex_pack
        .as_ref()
        .and_then(portable_hir_input::reader_policy);
    crate::program::apply_default_import_names(&mut program, &mut interner, &contract.default_import_names);

    // Entries are source-unit local. Check the parsed statements before CLI selection
    // or semantic lowering can discard an earlier body.
    let mut first_entry = None;
    for statement in &program.statements {
        if matches!(statement.kind, radix_syntax::StmtKind::Entry(_)) {
            if let Some(first_span) = first_entry {
                let first_line = body.as_bytes()[..first_span as usize]
                    .iter()
                    .filter(|&&byte| byte == b'\n')
                    .count()
                    + 1;
                diagnostics.push(
                    Diagnostic::from_id_bridged_with_message(
                        crate::diagnostics::DiagnosticId::DuplicateMainEntry,
                        format!("duplicate main block (first entry on body line {first_line})"),
                    )
                    .with_phase(DiagnosticPhase::Analysis)
                    .with_arg("first_line", first_line.to_string())
                    .with_source_context(name, body, statement.span),
                );
            } else {
                first_entry = Some(statement.span.start);
            }
        }
    }
    collect_target_policy_diagnostics(session.config.target, &program, name, &mut diagnostics);
    // Recovered-parse continuation: parse-phase diagnostics must not stop the
    // pipeline before semantic analysis — the recovered items' semantic errors
    // co-report with them. Target-policy (and below, CLI) errors still stop.
    if has_non_parse_diagnostic_errors(&diagnostics) {
        return Err(diagnostics);
    }

    let Ok(cli_program) =
        analyze_cli_program_for_source(cli_program_override, &program, &mut interner, name, body, &mut diagnostics)
    else {
        return Err(diagnostics);
    };

    let ModuleImportContract {
        namespace_exports,
        file_interfaces,
        namespace_seams,
        namespace_declarations,
        default_import_names: _,
        self_test_import,
        is_test_section,
    } = contract;
    let insere = insere::resolve_insere_files(&program, &interner, name);
    // Read the file's display words before the pack moves into the analysis.
    let display_tokens = lex_pack.as_ref().map_or_else(
        crate::runtime_contract::display_tokens::DisplayTokens::latin,
        crate::runtime_contract::display_tokens_from_pack,
    );

    let Ok(route_aliases) = resolve_peeled_route_aliases_for_config(&session.config, peeled, name, &mut diagnostics)
    else {
        return Err(diagnostics);
    };

    let Ok(semantic_result) = analyze_semantic_program(SemanticAnalysisInput {
        session,
        program: &program,
        interner: &mut interner,
        cli_program: cli_program.as_ref(),
        namespace_exports,
        namespace_seams,
        namespace_declarations,
        file_interfaces,
        name,
        body,
        diagnostics: &mut diagnostics,
        insere_files: insere.files,
        lex_pack,
        edition,
        self_test_import,
        is_test_section,
        route_aliases,
    }) else {
        return Err(diagnostics);
    };

    let rust_omit = collect_lane_policy_diagnostics(
        &semantic_result.radix_lanes,
        semantic_result.hir.as_ref(),
        session.config.target,
        name,
        &mut diagnostics,
        cli_program.as_ref(),
    );
    if has_diagnostic_errors(&diagnostics) {
        return Err(diagnostics);
    }

    let mut unit =
        analyzed_unit_from_semantic(interner, cli_program, semantic_result, display_tokens, name, &mut diagnostics)
            .map_err(|()| diagnostics)?;
    #[cfg(feature = "hir-fhir")]
    {
        unit.portable_policy = actual_reader_policy.unwrap_or_default();
    }
    unit.embedded_inputs = insere.inputs;
    // Target qualification settles import bindings and, where enabled, float
    // folds and build-time evaluation before emission. Source-preserving Faber
    // and FHIR routes keep authored constant forms instead.
    if let Err(qualify_errors) = qualify::qualify_for_target(&mut unit, &session.config, name, body) {
        let has_errors = qualify_errors.iter().any(Diagnostic::is_error);
        unit.diagnostics.extend(qualify_errors);
        if has_errors {
            return Err(unit.diagnostics);
        }
    }
    if !rust_omit.is_empty() {
        unit.hir
            .items
            .retain(|item| !rust_omit.contains(&item.def_id));
    }

    // Rust-only borrow/lifetime checks are target qualification, not base analysis.
    if session.config.target == Target::HirRust
        && let Err(borrow_errors) = semantic::qualify_rust_borrow(&unit.hir, &unit.resolver, &unit.types)
    {
        for err in &borrow_errors {
            unit.diagnostics
                .push(Diagnostic::from_semantic_error(name, body, err));
        }
        if unit.diagnostics.iter().any(Diagnostic::is_error) {
            return Err(unit.diagnostics);
        }
    }

    // Reject uncalled generic kernel annotations during analysis, rather than
    // letting emission fail later with a generic zero-entry message. Explicit
    // package export admissions widen only this diagnostic boundary.
    let orphan_diagnostics = nucleum_orphan_diagnostics(&unit, name, body, admissions);
    if !orphan_diagnostics.is_empty() {
        unit.diagnostics.splice(0..0, orphan_diagnostics);
        return Err(unit.diagnostics);
    }

    Ok(unit)
}
