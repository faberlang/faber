use super::*;

#[test]
// ===========================================================================
// Section M: Shader stage identity — compute, vertex, fragment
// ===========================================================================

fn lowers_kernel_annotation_to_compute_shader_stage() {
    let unit = analyze("@ nucleum\nfunctio kernel_entry() → vacuum { redde }");
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("MIR lowering succeeds");
    let function = &program.functions[0];
    assert_eq!(
        function.shader_stage,
        Some(MirKernelShaderStage::Compute),
        "@ nucleum must lower to MirKernelShaderStage::Compute"
    );
}

#[test]
fn vertex_annotation_requires_a_contract() {
    assert_stage_annotation_requires_contract("@ vertex\nfunctio vertex_entry() → vacuum { redde }");
}

#[test]
fn fragment_annotation_requires_a_contract() {
    assert_stage_annotation_requires_contract("@ fragment\nfunctio fragment_entry() → vacuum { redde }");
}

#[test]
fn lowers_plain_function_without_shader_stage() {
    let unit = analyze("functio plain() → vacuum { redde }");
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("MIR lowering succeeds");
    let function = &program.functions[0];
    assert_eq!(function.shader_stage, None, "plain function must have no shader stage");
}

#[test]
fn vertex_and_fragment_annotations_each_require_contracts() {
    assert_stage_annotation_requires_contract("@ vertex\n@ fragment\nfunctio conflict() → vacuum { redde }");
}

#[test]
fn vertex_annotation_requires_contract_even_on_a_kernel() {
    assert_stage_annotation_requires_contract("@ nucleum\n@ vertex\nfunctio conflict() → vacuum { redde }");
}

#[test]
fn vertex_method_annotation_requires_a_contract() {
    assert_stage_annotation_requires_contract(
        "genus Renderer {\n  varia signatus dummy = 0\n  @ vertex\n  functio draw() → vacuum { redde }\n}",
    );
}

#[test]
fn fragment_method_annotation_requires_a_contract() {
    assert_stage_annotation_requires_contract(
        "genus Renderer {\n  varia signatus dummy = 0\n  @ fragment\n  functio shade() → vacuum { redde }\n}",
    );
}

#[test]
fn vertex_annotation_is_rejected_even_with_an_empty_body() {
    assert_stage_annotation_requires_contract("@ vertex\nfunctio v() → vacuum { redde }");
}

// ──────────────────────────────────────────────────────────────────────
// F-024: variant_payload must report errors for missing metadata or arity
// mismatch instead of silently falling back to Ordered fields.
// ──────────────────────────────────────────────────────────────────────

#[test]
fn variant_payload_errors_on_missing_field_metadata() {
    let types = TypeTable::new();
    let span = Span::default();
    let mut builder = FunctionBuilder::new(&types);

    // No variant field metadata in the empty context — must error, not silently Ordered.
    let fields = builder.variant_payload(DefId(999), vec![MirOperand::Constant(MirConstant::Nil)], span);

    assert!(
        matches!(fields, MirAggregateFields::Ordered(_)),
        "degraded output must still be Ordered"
    );
    assert_eq!(builder.errors.len(), 1, "must report one error, got: {:?}", builder.errors);
    assert!(
        builder.errors[0]
            .issue
            .contains("variant_payload_field_metadata_missing"),
        "error issue must encode missing variant payload metadata, got: {}",
        builder.errors[0].issue
    );
}

#[test]
fn variant_payload_errors_on_arity_mismatch() {
    let types = TypeTable::new();
    let span = Span::default();
    let mut builder = FunctionBuilder::new(&types);

    // Inject a variant with 2 field names into the context.
    let variant = DefId(200);
    let field_a = Symbol(1);
    let field_b = Symbol(2);
    let variant_fields_map = {
        let mut map = FxHashMap::default();
        map.insert(variant, vec![field_a, field_b]);
        Arc::new(map)
    };
    builder.context.variant_fields = variant_fields_map;

    // Call with 1 arg when 2 are expected — must error, not silently Ordered.
    let fields = builder.variant_payload(variant, vec![MirOperand::Constant(MirConstant::Nil)], span);

    assert!(
        matches!(fields, MirAggregateFields::Ordered(_)),
        "degraded output must still be Ordered"
    );
    assert_eq!(builder.errors.len(), 1, "must report one error, got: {:?}", builder.errors);
    assert!(
        builder.errors[0]
            .issue
            .contains("variant_payload_arity_mismatch"),
        "error issue must encode variant payload arity mismatch, got: {}",
        builder.errors[0].issue
    );
}

#[test]
fn variant_payload_produces_named_fields_when_metadata_and_arity_match() {
    let types = TypeTable::new();
    let span = Span::default();
    let mut builder = FunctionBuilder::new(&types);

    // Inject a variant with 2 field names into the context.
    let variant = DefId(300);
    let field_a = Symbol(11);
    let field_b = Symbol(12);
    let variant_fields_map = {
        let mut map = FxHashMap::default();
        map.insert(variant, vec![field_a, field_b]);
        Arc::new(map)
    };
    builder.context.variant_fields = variant_fields_map;

    let fields = builder.variant_payload(
        variant,
        vec![
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Int(2)),
        ],
        span,
    );

    assert!(
        matches!(fields, MirAggregateFields::Named(_)),
        "must produce Named fields when metadata and arity match, got {fields:?}"
    );
    assert!(builder.errors.is_empty(), "no errors expected, got: {:?}", builder.errors);
}

// ---------------------------------------------------------------------------
// N — Shared MIR CLI-program lowering (wasm-host-parity promotion packet P1)
// ---------------------------------------------------------------------------

fn analyze_example_for_mir(rel: &str) -> AnalyzedModule {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(rel);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    analyze(&source)
}

/// Collect the field names of every `record` aggregate construct in the
/// lowered program, resolved against the lowering interner.
fn record_aggregate_fields(program: &MirProgram, interner: &Interner) -> Vec<Vec<String>> {
    let mut surfaces = Vec::new();
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::Construct { aggregate, .. } = &statement.kind else {
                    continue;
                };
                let MirAggregateFields::Named(items) = &aggregate.fields else {
                    continue;
                };
                if !matches!(aggregate.kind, MirAggregateKind::Record) {
                    continue;
                }
                let names = items
                    .iter()
                    .map(|item| interner.resolve(item.name).to_owned())
                    .collect::<Vec<_>>();
                surfaces.push(names);
            }
        }
    }
    surfaces
}

/// Locate the field value for `field` in the first record aggregate that
/// carries it.
fn record_field_value<'a>(function: &'a MirFunction, field: &str, interner: &Interner) -> Option<&'a MirOperand> {
    for block in &function.blocks {
        for statement in &block.statements {
            let MirStatementKind::Construct { aggregate, .. } = &statement.kind else {
                continue;
            };
            let MirAggregateFields::Named(items) = &aggregate.fields else {
                continue;
            };
            if let Some(item) = items
                .iter()
                .find(|item| interner.resolve(item.name) == field)
            {
                return Some(&item.value);
            }
        }
    }
    None
}

/// All ten `shared-mir` CLI-family rows (promotion packet P1 §2) must lower
/// through the default `lower_analyzed_unit` path — the
/// `allow_cli_program` gate is lifted and the shared lowering derives the
/// complete `argumenta` record surface from the CLI descriptor.
#[test]
fn cli_fixture_family_lowers_through_default_path() {
    let fixtures = [
        "reference/annotation/cli/cli.fab",
        "reference/keyword/argumenta/argumenta.fab",
        "reference/keyword/descriptio/descriptio.fab",
        "reference/keyword/exitus/exitus.fab",
        "reference/annotation/versio/versio.fab",
        "reference/keyword/operandus/operandus.fab",
        "reference/keyword/optio/optio.fab",
        "reference/keyword/ubique/ubique.fab",
        "reference/annotation/cli/cli-braced.fab",
        "reference/annotation/optio/optio-braced.fab",
    ];
    for fixture in fixtures {
        let analysis = analyze_example_for_mir(fixture);
        let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
            .unwrap_or_else(|errors| panic!("{fixture} must lower through the default path: {errors:?}"));
        let surfaces = record_aggregate_fields(lowered.validated.program(), &lowered.interner);
        assert!(
            !surfaces.is_empty(),
            "{fixture} must construct the CLI `argumenta` record aggregate through the default path, got: {surfaces:?}"
        );
    }
}

/// The shared entry/args contract carries the option/operand binding: the
/// entry `argumenta` record (global surface) and the `greet` command record
/// (global + command-local) are both constructed from the descriptor.
#[test]
fn cli_fab_subcommand_records_carry_option_and_operand_binding() {
    let analysis = analyze_example_for_mir("reference/annotation/cli/cli.fab");
    let lowered =
        lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default()).expect("lower cli/cli.fab");
    let surfaces = record_aggregate_fields(lowered.validated.program(), &lowered.interner);
    assert!(
        surfaces.contains(&vec!["verbose".to_owned()]),
        "entry record must bind the global verbose option, got: {surfaces:?}"
    );
    assert!(
        surfaces.contains(&vec!["verbose".to_owned(), "nomen".to_owned()]),
        "greet record must bind the global verbose option and the nomen operand, got: {surfaces:?}"
    );

    let greet = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "greet")
        })
        .expect("greet command function");
    // Global flag default: false. Required operand placeholder: empty text.
    let verbose = record_field_value(greet, "verbose", &lowered.interner).expect("greet record binds verbose");
    assert!(
        matches!(verbose, MirOperand::Constant(MirConstant::Bool(false))),
        "verbose flag must carry its typed default false, got: {verbose:?}"
    );
    let nomen = record_field_value(greet, "nomen", &lowered.interner).expect("greet record binds nomen");
    let MirOperand::Constant(MirConstant::String(symbol)) = nomen else {
        panic!("nomen must carry a textus placeholder, got: {nomen:?}");
    };
    assert_eq!(lowered.interner.resolve(*symbol), "", "nomen placeholder is the empty textus");
}

/// Option/operand binding semantics through the shared path: flags default to
/// false, undefaulted value options to `nihil`, rest operands to an empty
/// array aggregate.
#[test]
fn cli_option_and_operand_binding_typed_defaults() {
    let optio = analyze_example_for_mir("reference/keyword/optio/optio.fab");
    let lowered =
        lower_analyzed_unit(optio.application_view(), MirLoweringOptions::default()).expect("lower optio/optio.fab");
    let surfaces = record_aggregate_fields(lowered.validated.program(), &lowered.interner);
    assert!(
        surfaces.contains(&vec!["verbose".to_owned(), "count".to_owned()]),
        "optio record must bind verbose and count, got: {surfaces:?}"
    );
    let entry = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.source.is_none() && function.name.is_none())
        .expect("synthetic entry function");
    let verbose = record_field_value(entry, "verbose", &lowered.interner).expect("verbose binding");
    assert!(
        matches!(verbose, MirOperand::Constant(MirConstant::Bool(false))),
        "verbose flag default false, got: {verbose:?}"
    );
    let count = record_field_value(entry, "count", &lowered.interner).expect("count binding");
    assert!(
        matches!(count, MirOperand::Constant(MirConstant::Nil)),
        "undefaulted value option is nihil, got: {count:?}"
    );

    let operandus = analyze_example_for_mir("reference/keyword/operandus/operandus.fab");
    let lowered = lower_analyzed_unit(operandus.application_view(), MirLoweringOptions::default())
        .expect("lower operandus/operandus.fab");
    let entry = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.source.is_none() && function.name.is_none())
        .expect("synthetic entry function");
    let files = record_field_value(entry, "files", &lowered.interner).expect("files rest binding");
    assert!(
        matches!(files, MirOperand::Temp(_)),
        "rest operand must bind an empty array aggregate temp, got: {files:?}"
    );
    let input = record_field_value(entry, "input", &lowered.interner).expect("input binding");
    assert!(
        matches!(input, MirOperand::Constant(MirConstant::String(_))),
        "required operand carries a textus placeholder, got: {input:?}"
    );
}

// ---------------------------------------------------------------------------
// O — P3 frontend async/promissum fixtures (wasm-host-parity packet P3)
// ---------------------------------------------------------------------------

/// Shared analysis path: prepare the program-layer import contract and
/// analyze a corpus fixture. Bare `analyze_source` stays fail-closed
/// (empty contracts); on-disk async providers need the prepared path.
fn analyze_example_for_mir_async(rel: &str) -> AnalyzedModule {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(rel);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    let session = Session::new(
        la_config()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    crate::program::analyze_prepared_program_path(&session, &path, &source).unwrap_or_else(|diagnostics| {
        let facts: Vec<String> = diagnostics
            .iter()
            .map(|d| format!("{:?} {:?}", d.diagnostic_id, d.args))
            .collect();
        panic!("{rel} must analyze: {facts:?}")
    })
}

/// The three `frontend_analysis_failed` rows (promotion packet P3 §2) must
/// analyze through the prepared program-layer contract (RTR1b) and lower
/// to non-empty MIR without the await/yield rejection — closing the
/// SEM010/SEM011 analysis gap and the `unsupported_mir_lowering_await_yield_expression`
/// lowering gap in one shared path.
#[test]
fn async_fixture_family_analyzes_and_lowers_through_shared_path() {
    for fixture in [
        "reference/concept/async-fs-leget/async-solum-leget.fab",
        "reference/concept/async-tempus-dormiet/async-tempus-dormiet.fab",
        "reference/concept/fs-lege-carpe-hauri/solum-lege-generic.fab",
    ] {
        let analysis = analyze_example_for_mir_async(fixture);
        assert!(
            !analysis.diagnostics.iter().any(|d| {
                matches!(
                    d.diagnostic_id,
                    Some(
                        crate::diagnostics::DiagnosticId::AwaitBindRequiresPromise
                            | crate::diagnostics::DiagnosticId::YieldRequiresPromise
                            | crate::diagnostics::DiagnosticId::DynamicReceiverMethodTypeArgs
                    )
                )
            }),
            "{fixture} must not reject await/cede on promissum-returning receivers: {:?}",
            analysis.diagnostics
        );
        let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
            .unwrap_or_else(|errors| panic!("{fixture} must lower: {errors:?}"));
        assert!(
            !lowered.validated.program().functions.is_empty(),
            "{fixture} must lower to a non-empty MIR program"
        );
    }
}

/// `await tempus.dormiet(ms)` lowers the awaited provider call (the promissum
/// carrier temp) and discards the payload; the tempus:dormiet route survives.
#[test]
fn async_tempus_await_lowers_provider_call_and_discards_payload() {
    let analysis = analyze_example_for_mir_async("reference/concept/async-tempus-dormiet/async-tempus-dormiet.fab");
    let lowered =
        lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default()).expect("lower async tempus");
    let dump = crate::mir::dump_program(lowered.validated.program());
    let provider_calls = dump.matches("runtime provider").count();
    assert!(
        provider_calls >= 2,
        "tempus expectet + dormiet routes must lower through the shared provider intrinsic ({provider_calls} calls):\n{dump}"
    );
    assert!(
        !dump.contains("unsupported"),
        "no unsupported surface in the async tempus unit:\n{dump}"
    );
}

/// `await_const` on a promissum-returning receiver binds the payload carrier
/// into the awaited local (the shared payload-carrier fact).
#[test]
fn async_only_await_const_binds_payload_carrier() {
    let analysis = analyze_example_for_mir_async("reference/concept/async-fs-leget/async-solum-leget.fab");
    let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("lower async solum leget");
    let dump = crate::mir::dump_program(lowered.validated.program());
    assert!(
        dump.matches("runtime provider").count() >= 2,
        "solum scribe + leget routes must lower through the shared provider intrinsic:\n{dump}"
    );
    assert!(
        !dump.contains("unsupported"),
        "no unsupported surface in the async solum leget unit:\n{dump}"
    );
}

/// `redde exspecta future` (await-and-return) materializes the awaited payload into the
/// enclosing function's declared return carrier so the return terminator
/// validates against the declared (payload) return type.
#[test]
fn return_await_awaits_promise_and_returns_payload() {
    let source = r"
functio fetch() fiet → signatus {
    redde 42
}
functio forward() fiet → signatus {
    redde exspecta fetch()
}
incipit fiet {
    nota 1
}
";
    let analysis = analyze(source);
    let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("lower redde exspecta unit");
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .any(|function| function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "forward")),
        "forward function must lower"
    );
    let dump = crate::mir::dump_program(lowered.validated.program());
    assert!(
        !dump.contains("unsupported"),
        "no unsupported surface in the redde exspecta unit:\n{dump}"
    );
}

/// An awaited `@ future` call produces the success payload, so a void-payload
/// async call lowers to a destination-less `Call` rather than a
/// `promissum<vacuum>` temp. This pins both halves of the async-callee typing
/// change at the statement level (c75db9ed-11).
#[test]
fn await_future_void_call_validates() {
    let source = r"
functio pause() fiet → vacuum {
    nota 0
}

incipit fiet {
    exspecta pause()
}
";
    let analysis = analyze(source);
    let lowered =
        lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default()).expect("lower await unit");

    let pause = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "pause")
        })
        .and_then(|function| function.source)
        .expect("pause function must lower with a source definition");

    let mut destinations = Vec::new();
    for function in &lowered.validated.program().functions {
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::Call { destination, callee: MirCallee::Definition { source, .. }, .. } =
                    &statement.kind
                    && *source == pause
                {
                    destinations.push(destination.is_some());
                }
            }
        }
    }

    assert!(!destinations.is_empty(), "the await of pause() must lower to a definition call");
    assert!(
        destinations.iter().all(|has_destination| !has_destination),
        "a void-payload async call must have no destination temp: {destinations:?}"
    );
}

/// An awaited in-unit generic `@ future` call instantiates its payload, so the
/// call destination temp carries the concrete `T` (`textus` here) rather than
/// the callee's declared `promissum<T>` handle. Pins the non-void generic case
/// the void-only async tests could not see (c75db9ed-13.1).
#[test]
fn await_generic_future_call_destination_is_instantiated() {
    let source = r#"
functio lege<T>(T x) fiet → T {
    redde x
}

incipit fiet {
    sit textus corpus ↢ lege<textus>("verbum")
    nota 1
}
"#;
    let analysis = analyze(source);
    let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("lower awaited generic unit");

    let dump = crate::mir::dump_program(lowered.validated.program());
    assert!(
        !dump.contains("unsupported"),
        "no unsupported surface in the awaited generic unit:\n{dump}"
    );

    let lege = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "lege")
        })
        .and_then(|function| function.source)
        .expect("lege function must lower with a source definition");

    let types = lowered.validated.validation().types.as_table();

    let mut destination_types = Vec::new();
    for function in &lowered.validated.program().functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::Call { destination, callee, .. } = &statement.kind else {
                    continue;
                };
                // The generic callee monomorphizes to a definition-backed
                // `Function`; a non-generic in-unit callee stays `Definition`.
                // Resolve either back to `lege`'s source definition.
                let callee_source = match callee {
                    MirCallee::Definition { source, .. } => Some(*source),
                    MirCallee::Function(id) => lowered
                        .validated
                        .program()
                        .functions
                        .iter()
                        .find(|candidate| candidate.id == *id)
                        .and_then(|candidate| candidate.source),
                    MirCallee::Closure(_) | MirCallee::Value(_) => None,
                };
                if callee_source != Some(lege) {
                    continue;
                }
                let place = destination
                    .as_ref()
                    .expect("an awaited non-void generic call must carry a destination temp");
                let MirPlaceBase::Temp(temp_id) = place.base else {
                    panic!("awaited generic call destination must be an unprojected temp: {place:?}");
                };
                let temp = function
                    .temps
                    .iter()
                    .find(|temp| temp.id == temp_id)
                    .expect("destination temp must exist on the owning function");
                destination_types.push(temp.ty.semantic_id());
            }
        }
    }

    assert!(
        !destination_types.is_empty(),
        "the await of lege<textus>() must lower to a definition call"
    );
    let textus = Type::Primitive(Primitive::String);
    assert!(
        destination_types.iter().all(|id| types.get(*id) == &textus),
        "awaited generic call destination must carry the instantiated payload, not promissum<textus>: {:?}",
        destination_types
            .iter()
            .map(|id| types.get(*id))
            .collect::<Vec<_>>()
    );
}

// ===========================================================================
// Section N — CDA-U6: `↤` conversion-directed assignment lowering
// ===========================================================================
