//! Regression coverage for return operand types emitted from distinct HIR spellings.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::AnalysisStamp;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

pub(super) fn corpus_body(case: &str) -> &str {
    case.split_once("+++ faber\n")
        .map(|(_, body)| body)
        .expect("behavior case has a Faber source section")
}

fn lower_source(source: &str, expected: &[&str]) -> Result<(), Vec<MirError>> {
    lower_source_in("la", source, expected)
}

pub(super) fn lower_source_in(locale: &str, source: &str, expected: &[&str]) -> Result<(), Vec<MirError>> {
    with_lowered_in(locale, source, |lowered| {
        for name in expected {
            let function = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|function| {
                    function
                        .name
                        .is_some_and(|symbol| lowered.interner.resolve(symbol) == *name)
                })
                .unwrap_or_else(|| panic!("missing lowered function {name}"));
            assert!(
                function
                    .blocks
                    .iter()
                    .any(|block| matches!(block.terminator.kind, MirTerminatorKind::Return(Some(_)))),
                "{name} has no value return"
            );
        }
    })
}

/// Analyze, lower and validate one module, then hand the validated unit to `inspect`.
pub(super) fn with_lowered_in(
    locale: &str,
    source: &str,
    inspect: impl FnOnce(&LoweredMirUnit<'_>),
) -> Result<(), Vec<MirError>> {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("load locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())?;
    inspect(&lowered);
    Ok(())
}

#[test]
fn ref_return_from_reference_parameters_validates() {
    let source = include_str!(
        "../../../../corpus/behavior/const-share-into-var/reference-result-alias-free-function-two-reference-params-over-fresh-locals-is-accepted/main.fab"
    );
    lower_source(corpus_body(source), &["pick", "f"])
        .unwrap_or_else(|errors| panic!("reference return MIR failed: {errors:?}"));
}

#[test]
fn pinned_unknown_message_access_validates_as_a_return() {
    let source = include_str!(
        "../../../../corpus/behavior/fieldless-type-access/pinned-exception-message-on-unknown-is-accepted/main.fab"
    );
    lower_source(corpus_body(source), &["f"])
        .unwrap_or_else(|errors| panic!("pinned unknown message MIR failed: {errors:?}"));
}

#[test]
fn other_pinned_field_access_exceptions_still_validate() {
    for source in [
        include_str!(
            "../../../../corpus/behavior/fieldless-type-access/pinned-exception-nuntius-on-textus-is-accepted/main.fab"
        ),
        include_str!(
            "../../../../corpus/behavior/fieldless-type-access/pinned-exception-map-dot-key-lookup-is-accepted/main.fab"
        ),
    ] {
        lower_source(corpus_body(source), &["f"])
            .unwrap_or_else(|errors| panic!("pinned field access MIR failed: {errors:?}"));
    }
}

#[test]
fn named_type_trailing_defaults_validate_at_returns() {
    let source = include_str!(
        "../../../../corpus/behavior/named-type-defaults/zero-argument-named-types-apply-trailing-defaults/main.fab"
    );
    lower_source(corpus_body(source), &["use_alias", "make_box", "make_maybe", "use_contract"])
        .unwrap_or_else(|errors| panic!("defaulted named type MIR failed: {errors:?}"));
}

#[test]
fn stored_failable_async_future_refuses_until_carrier() {
    let source = include_str!(
        "../../../../corpus/behavior/typecheck/rejects-stored-failable-async-future-until-carrier/main.fab"
    );
    let errors = lower_source(corpus_body(source), &["store"]).expect_err("stored promise must be refused");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "unsupported_mir_lowering_async_value_carrier_not_yet")
    );
}

#[test]
fn pinned_unknown_message_with_caller_validates() {
    let source =
        include_str!("../../../../corpus/behavior/fieldless-type-access/pinned-unknown-message-call-runtime/main.fab");
    lower_source(corpus_body(source), &["f", "text_message"])
        .unwrap_or_else(|errors| panic!("pinned unknown message with caller MIR failed: {errors:?}"));
}

#[test]
fn stored_failable_async_future_with_caller_refuses_until_carrier() {
    let source =
        include_str!("../../../../corpus/behavior/typecheck/stored-failable-async-future-call-runtime/main.fab");
    let errors = lower_source(corpus_body(source), &["store"]).expect_err("stored promise must be refused");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "unsupported_mir_lowering_async_value_carrier_not_yet")
    );
}

#[test]
fn return_shapes_with_callers_validate() {
    let reference =
        include_str!("../../../../corpus/behavior/const-share-into-var/reference-result-alias-call-runtime/main.fab");
    lower_source(
        corpus_body(reference),
        &["pick", "pick_second", "f", "empty_first", "second_length"],
    )
    .unwrap_or_else(|errors| panic!("reference return with caller MIR failed: {errors:?}"));

    let defaults =
        include_str!("../../../../corpus/behavior/named-type-defaults/trailing-defaults-return-call-runtime/main.fab");
    lower_source(
        corpus_body(defaults),
        &[
            "use_alias",
            "use_words",
            "use_explicit",
            "make_box",
            "make_maybe",
            "use_contract",
        ],
    )
    .unwrap_or_else(|errors| panic!("defaulted returns with callers MIR failed: {errors:?}"));
}

#[test]
fn nested_default_alias_return_validates() {
    let source = r#"
typus Words<T = textus> = lista<T>
functio use_words(Words value) → lista<textus> {
    redde value
}
functio make_words(lista<textus> value) → Words {
    redde value
}
typus Counts<T = numerus> = tabula<textus, T>
functio make_counts(tabula<textus, numerus> value) → Counts {
    redde value
}
incipit {}
"#;
    lower_source(source, &["use_words", "make_words", "make_counts"])
        .unwrap_or_else(|errors| panic!("nested default alias return MIR failed: {errors:?}"));
}

#[test]
fn prelaunch_prefix_respects_barriers_and_panic() {
    let source = r#"
@ kernel
fn guard(i32 n) → i32 {
    assert n ≻ 0
    return n
}
@ kernel
fn trailing(i32 n) → i32 {
    assert n ≻ 0
    let i32 value ← n + 1
    return value
}
@ kernel
fn stopped(i32 n) → i32 {
    pass
    assert n ≻ 0
    return n
}
@ kernel
fn range_stopped(i32 n) → i32 {
    let range<i32> window ← n ‥ n
    assert n ≻ 0
    return n
}
@ kernel
fn panic_guard(i32 n) → i32 {
    if n ≡ 0 { panic "bad" }
    return n
}
@ kernel
fn throw_guard(i32 n) → i32 ⇥ string {
    if n ≡ 0 { throw "bad" }
    return n
}
@ kernel
fn throw_tail(i32 n) → i32 ⇥ string {
    if n ≡ 0 { throw "bad" }
    return n
}
@ kernel
fn panic_extra(i32 n) → i32 {
    if n ≡ 0 {
        panic "bad"
        pass
    }
    return n
}
"#;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("English pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    // Source throw is a statement; synthesize the HIR-only tail shape.
    let mut hir = analysis.hir.as_ref().unwrap().clone();
    let function = hir
        .items
        .iter_mut()
        .find_map(|item| match &mut item.kind {
            HirItemKind::Function(function) if parsed.interner.resolve(function.name) == "throw_tail" => Some(function),
            _ => None,
        })
        .unwrap();
    let HirStatementKind::Expr(expr) = &mut function.body.as_mut().unwrap().statements[0].kind else {
        panic!("if statement")
    };
    let HirExpressionKind::If { then_block, .. } = &mut expr.kind else {
        panic!("if expression")
    };
    let HirStatementKind::Expr(throw) = then_block.statements.remove(0).kind else {
        panic!("throw statement")
    };
    then_block.expr = Some(Box::new(throw));
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: &hir,
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("lower kernels");
    for (name, expected) in [
        ("guard", true),
        ("trailing", true),
        ("stopped", false),
        ("range_stopped", false),
        ("panic_guard", true),
        ("throw_guard", true),
        ("throw_tail", false),
        ("panic_extra", false),
    ] {
        let function = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|f| f.name.is_some_and(|s| lowered.interner.resolve(s) == name))
            .unwrap();
        let metadata = &lowered.device_function_metadata[&function.id];
        assert_eq!(metadata.prelaunch.is_some(), expected, "{name}");
    }
    let prelaunch = |name: &str| {
        let function = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|f| f.name.is_some_and(|s| lowered.interner.resolve(s) == name))
            .unwrap();
        let id = lowered.device_function_metadata[&function.id]
            .prelaunch
            .unwrap();
        lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|f| f.id == id)
            .unwrap()
    };
    assert_eq!(prelaunch("guard").locals.len(), prelaunch("trailing").locals.len());
    assert_eq!(
        prelaunch("guard")
            .blocks
            .iter()
            .map(|b| b.statements.len())
            .sum::<usize>(),
        prelaunch("trailing")
            .blocks
            .iter()
            .map(|b| b.statements.len())
            .sum::<usize>()
    );
}

#[test]
fn nullable_fallthrough_and_sealed_returns_lower_without_errors() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let option = types.option(number);
    for ty in [
        types.primitive(Primitive::Json),
        types.primitive(Primitive::Value),
        option,
    ] {
        for explicit in [false, true] {
            let mut builder = FunctionBuilder::new(&types);
            builder.signature.declared_return = Some(MirType::semantic(ty));
            let mut body = HirBlock::default();
            if explicit {
                body.statements.push(HirStatement {
                    id: HirId(1),
                    kind: HirStatementKind::Return(Some(HirExpression {
                        id: HirId(2),
                        kind: HirExpressionKind::Literal(HirLiteral::Nil),
                        ty: Some(ty),
                        span: Span::default(),
                    })),
                    span: Span::default(),
                });
            }
            let blocks = builder.lower_body(&body);
            assert!(
                builder.errors.is_empty(),
                "type {ty:?}, explicit {explicit}: {:?}",
                builder.errors
            );
            assert_eq!(blocks.len(), 1);
            if explicit {
                assert!(matches!(blocks[0].terminator.kind, MirTerminatorKind::Return(Some(_))));
            } else {
                assert!(matches!(
                    blocks[0].terminator.kind,
                    MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Nil)))
                ));
            }
        }
    }
}

/// Lower one analyzed source and run its explicit entry on the interpreter.
fn run_lowered_entry(source: &str) -> Vec<String> {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load Latin locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("fault nuntius MIR failed: {errors:?}"));
    let mut host = radix_mir_interpreter::BufferHost::default();
    radix_mir_interpreter::run_entry(&lowered.validated, &mut host)
        .unwrap_or_else(|errors| panic!("fault nuntius run failed: {errors:?}"));
    host.stdout_lines
}

fn faber_section(case: &str) -> &str {
    let body = case
        .split_once("+++ faber\n")
        .map(|(_, body)| body)
        .expect("behavior case has a Faber source section");
    body.split_once("\n+++ ").map_or(body, |(body, _)| body)
}

#[test]
fn fault_carrier_message_lowers_and_runs_on_the_interpreter() {
    let source = include_str!("../../../../corpus/behavior/fault-nuntius/nuntius-on-fault-carriers/main.fab");
    assert_eq!(
        run_lowered_entry(faber_section(source)),
        [
            "list window out of bounds",
            "text window out of bounds",
            "text to integer conversion failed",
            "expected non-negative integer index",
            "plain text",
            "expected non-negative integer index",
        ]
    );
}

#[test]
fn fault_message_mixed_with_ordinary_fields() {
    let source = r#"
genus Epistula {
    varia textus nuntius
}

discretio Responsum {
    @ commune
    textus nuntius
    Prima,
    Altera
}

functio structa(IndexFault ∪ Epistula res) → textus {
    redde res.nuntius
}

functio enumera(IndexFault ∪ Responsum res) → textus {
    redde res.nuntius
}

incipit {
    varia IndexFault culpa ← finge IndexFault.NegativeIndex
    varia Responsum prima ← finge Responsum.Prima { nuntius = "enum message" }
    varia Responsum altera ← finge Responsum.Altera { nuntius = "other message" }
    nota structa(culpa)
    nota structa(Epistula { nuntius = "struct message" })
    nota enumera(culpa)
    nota enumera(prima)
    nota enumera(altera)
}

"#;
    assert_eq!(
        run_lowered_entry(source),
        [
            "expected non-negative integer index",
            "struct message",
            "expected non-negative integer index",
            "enum message",
            "other message",
        ]
    );
}

#[test]
fn stored_failable_async_future_local_refuses_until_carrier() {
    let source = include_str!(
        "../../../../corpus/behavior/async-await/rejects-await-directed-failable-promise-until-carrier/main.fab"
    );
    let errors = lower_source(corpus_body(source), &[]).expect_err("stored promise must be refused");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "unsupported_mir_lowering_async_value_carrier_not_yet")
    );
}

#[test]
fn reddet_failable_async_future_direct_await_lowers() {
    let source = include_str!("../../../../corpus/behavior/async-await/reddet-failable-await-future-runtime/main.fab");
    lower_source(corpus_body(source), &["caller"]).expect("directly awaited promise should lower");
}

#[test]
fn nested_failable_async_future_in_await_refuses_until_carrier() {
    let source =
        include_str!("../../../../corpus/behavior/async-await/rejects-nested-failable-promise-until-carrier/main.fab");
    let errors = lower_source(corpus_body(source), &[]).expect_err("nested promise must be refused");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "unsupported_mir_lowering_async_value_carrier_not_yet")
    );
}

#[test]
fn stored_failable_async_callable_value_refuses_until_carrier() {
    let source =
        include_str!("../../../../corpus/behavior/async-await/rejects-stored-failable-async-callable-value/main.fab");
    let errors = lower_source(corpus_body(source), &["store"]).expect_err("stored promise must be refused");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "unsupported_mir_lowering_async_value_carrier_not_yet")
    );
}

#[test]
fn awaited_failable_async_callable_value_does_not_refuse_carrier() {
    let source = r#"
functio fetch() fiet → numerus ⇥ textus { redde 42 }
functio caller() fiet → numerus ⇥ textus {
    sit _ operation ← fetch
    redde exspecta operation()
}
incipit {}
"#;
    let errors = lower_source(source, &["caller"]).expect_err("async function values are not yet supported");
    assert!(
        errors.iter().any(|error| error.issue
            == "unsupported_mir_lowering_async_generator_or_generic_function_used_as_a_value_not_yet")
    );
    assert!(
        !errors
            .iter()
            .any(|error| error.issue == "unsupported_mir_lowering_async_value_carrier_not_yet")
    );
}

#[test]
fn nullable_default_forwarding_lowers() {
    let case = include_str!("../../../../corpus/behavior/call-defaults/nullable-forwarding/main.fab");
    let source = corpus_body(case).split_once("+++ text stdout").unwrap().0;
    lower_source_in("en", source, &["describe", "relay", "fallback", "flag"])
        .expect("nullable defaults and forwarding lower to valid MIR");
}

#[test]
fn name_hole_direct_await_of_failable_async_call_lowers() {
    let source = r#"
fn load(int x) async → int ⇥ string {
    if x ≺ 0 { throw "neg" }
    return x
}

fn ping() async → int {
    return 1
}

fn diverge() async → never ⇥ string {
    throw "boom"
}

class Loader {
    fn fetch(int x) async → int ⇥ string {
        if x ≺ 0 { throw "neg" }
        return x
    }
}

fn relay(int x) async → int ⇥ string {
    let int ? ↢ load(x)
    let _ ? ↢ load(x)
    let int ? ← await load(x)
    let _ ? ← await load(x)
    let int ? ↢ ping()
    let Loader loader ← Loader {}
    let int ? ↢ loader.fetch(x)
    return x
}

main async {
    do {
        let int ? ↢ load(5)
        let int ? ↢ load(-2)
        let _ ? ↢ load(-3)
        let int ? ← await load(-4)
        let never ? ↢ diverge()
    }
    catch e {
        let string ? ← e
    }
}
"#;
    lower_source_in("en", source, &["load", "ping", "relay"])
        .expect("direct name-hole awaits of failable and infallible async calls should lower cleanly");
}

#[test]
fn mixed_family_caught_errors_lower_and_validate() {
    // A lexical catch that collects a fault family beside an ordinary error
    // type lowers through the validated MIR: each failable call writes its own
    // error representation on its error edge before the handler's union slot.
    let source = r#"
functio cadit_textum() → numerus ⇥ textus {
    iace "x"
}

functio cadit_indicem() → numerus ⇥ IndexFault {
    iace finge IndexFault.NegativeIndex
}

functio f() → numerus {
    fac {
        si verum {
            redde cadit_textum()
        } secus {
            redde cadit_indicem()
        }
    } cape err {
        redde 0
    }
}
"#;
    lower_source(source, &["f"]).expect("mixed catch lowers and validates");
}
