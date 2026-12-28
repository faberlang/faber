#![cfg(feature = "private-tests")]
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
        .map(|(_, body)| body.split("\n+++ ").next().unwrap_or(body))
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
    config.file_interfaces.insert(
        radix_semantic::deprecated_io::CONSOLE.to_owned(),
        radix_semantic::test_support::console_stand_in(),
    );
    config
        .file_interfaces
        .insert("console".to_owned(), radix_semantic::test_support::console_stand_in());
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
fn stored_failable_async_future_carrier_lowers() {
    let source = r#"
fn flag(bool value) → bool { return value }
fn fetch(bool fail) async → signed ⇥ string {
    if fail { throw "bad" }
    return 42
}
fn store(bool fail) → async<int ⇥ string> {
    return fetch(flag(fail))
}
fn consume(async<int ⇥ string> pending) async → signed ⇥ string {
    let signed value ↢ pending
    return value
}
fn caller(bool fail) async → signed ⇥ string {
    let signed value ↢ consume(store(fail))
    return value
}
fn nested(bool fail) async → signed ⇥ string {
    let signed value ↢ consume(fetch(fail))
    return value
}
main async {}
"#;
    with_lowered_in("en", source, |lowered| {
        let functions = &lowered.validated.program().functions;
        let named = |name: &str| {
            functions
                .iter()
                .find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == name))
                .expect(name)
        };
        let store = named("store");
        assert!(
            store
                .blocks
                .iter()
                .flat_map(|b| &b.statements)
                .any(|s| matches!(&s.kind, MirStatementKind::Call { .. })),
            "argument executes at creation"
        );
        let consume = named("consume");
        assert!(
            consume.blocks.iter().any(|b| matches!(
                &b.terminator.kind,
                MirTerminatorKind::TryCall { callee: MirCallee::Value(_), .. }
            )),
            "parameter is called at await"
        );
        assert!(
            consume
                .blocks
                .iter()
                .any(|b| matches!(&b.terminator.kind, MirTerminatorKind::ReturnError(_)))
        );
        assert!(
            functions.iter().any(|f| f.name.is_none()
                && f.error_ty.is_some()
                && f.blocks
                    .iter()
                    .any(|b| matches!(&b.terminator.kind, MirTerminatorKind::TryCall { .. }))
                && f.blocks
                    .iter()
                    .any(|b| matches!(&b.terminator.kind, MirTerminatorKind::ReturnError(_)))),
            "thunk forwards both exits"
        );
        named("caller");
        named("nested");
    })
    .expect("cross-boundary carriers should validate");
}

#[test]
fn pinned_unknown_message_with_caller_validates() {
    let source =
        include_str!("../../../../corpus/behavior/fieldless-type-access/pinned-unknown-message-call-runtime/main.fab");
    lower_source(corpus_body(source), &["f", "text_message"])
        .unwrap_or_else(|errors| panic!("pinned unknown message with caller MIR failed: {errors:?}"));
}

#[test]
fn stored_failable_async_future_with_caller_lowers() {
    let source =
        include_str!("../../../../corpus/behavior/typecheck/stored-failable-async-future-call-runtime/main.fab");
    let declarations = corpus_body(source)
        .split("incipit fiet")
        .next()
        .unwrap()
        .replace("    console.out ⇇ \"arg\\n\"\n", "")
        .replace("    console.out ⇇ \"body\\n\"\n", "");
    lower_source(&declarations, &["store"]).expect("stored promise should lower");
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

#[test]
fn stored_failable_async_future_local_lowers() {
    let source = include_str!(
        "../../../../corpus/behavior/async-await/rejects-await-directed-failable-promise-until-carrier/main.fab"
    );
    lower_source(corpus_body(source), &["caller"]).expect("stored promise should lower");
}

#[test]
fn stored_failable_arrow_await_lowers() {
    let source = include_str!("../../../../corpus/behavior/async-await/arrow-exspecta-failable/main.fab");
    lower_source(corpus_body(source), &["caller"]).expect("stored arrow await should lower");
}

#[test]
fn stored_failable_literal_call_across_statement_lowers() {
    let source = r#"
fn fetch(bool fail) async → signed ⇥ string {
    if fail { throw "bad" }
    return 42
}
fn caller(bool ignored) async → signed ⇥ string {
    let _ pending ← fetch(false)
    let signed marker ← 1
    let signed value ↢ pending
    return value
}
fn failure() async → signed ⇥ string {
    let _ pending ← fetch(true)
    let signed marker ← 2
    let signed value ↢ pending
    return value
}
main async {}
"#;
    lower_source_in("en", source, &["caller", "failure"]).expect("literal calls should lower");
    let inert_source = source
        .replace("fetch(false)", "fetch(ignored)")
        .replace("let signed marker ← 1", "let bool marker ← true");
    lower_source_in("en", &inert_source, &["caller"]).expect("inert middle binding should lower");
    let captured_source = source.replace("fetch(false)", "fetch(ignored)");
    lower_source_in("en", &captured_source, &["caller"]).expect("boolean arguments should be captured");
    let mutation_source = source.replace(
        "let _ pending ← fetch(false)\n    let signed marker ← 1",
        "mut bool flag ← false\n    let _ pending ← fetch(flag)\n    flag ← true",
    );
    lower_source_in("en", &mutation_source, &["caller"]).expect("captured argument should survive mutation");
    let integers = r#"
fn fetch(signed number) async → signed ⇥ string {
    if number ≺ 0 { throw "bad" }
    return number
}
fn caller(signed initial) async → signed ⇥ string {
    mut signed number ← initial
    let _ pending ← fetch(number)
    number ← 99
    let signed value ↢ pending
    return value
}
main async {}
"#;
    lower_source_in("en", integers, &["caller"]).expect("integer arguments should be captured");
    let floats = integers
        .replace("signed number", "float number")
        .replace("signed initial", "float initial")
        .replace("number ≺ 0", "number ≺ 0.0")
        .replace("number ← 99", "number ← 99.0")
        .replace("return number", "return 42");
    lower_source_in("en", &floats, &["caller"]).expect("float arguments should be captured");
    let partial_default =
        integers.replace("fn fetch(signed number)", "fn fetch(signed number, bool fail coalesce false)");
    lower_source_in("en", &partial_default, &["caller"])
        .expect("explicit arguments with a literal default should be captured");
    let texts = r#"
fn fetch(string text) async → signed ⇥ string {
    if text ≡ "bad" { throw "bad" }
    return 42
}
fn caller(string initial) async → signed ⇥ string {
    mut string text ← initial
    let _ pending ← fetch(text)
    text ← "changed"
    let signed value ↢ pending
    return value
}
main async {}
"#;
    lower_source_in("en", texts, &["caller"]).expect("string arguments should be captured");
    let ascii = texts
        .replace("string text", "ascii text")
        .replace("string initial", "ascii initial")
        .replace("\"bad\"", "'bad'")
        .replace("\"changed\"", "'changed'")
        .replace("throw 'bad'", "throw \"bad\"");
    lower_source_in("en", &ascii, &["caller"]).expect("ascii arguments should be captured");
    let chars = r#"
fn fetch(char c) async → signed ⇥ string {
    if c ≡ 'a' { throw "bad" }
    return 42
}
fn caller(char initial) async → signed ⇥ string {
    mut char c ← initial
    let _ pending ← fetch(c)
    c ← 'b'
    let signed value ↢ pending
    return value
}
main async {}
"#;
    lower_source_in("en", chars, &["caller"]).expect("char arguments should be captured");
    let returned = integers.replace("let signed value ↢ pending\n    return value", "return await pending");
    lower_source_in("en", &returned, &["caller"]).expect("return-await of stored carrier should lower");
    let discarded = integers.replace("let signed value ↢ pending\n    return value", "await pending\n    return 42");
    lower_source_in("en", &discarded, &["caller"]).expect("discarded await of stored carrier should lower");
    let arrow = include_str!("../../../../corpus/behavior/async-await/arrow-exspecta-failable/main.fab");
    lower_source(corpus_body(arrow), &["caller"]).expect("arrow-await stored carrier should lower");
    let default_source = source
        .replace("fn fetch(bool fail)", "fn fetch(bool fail coalesce false)")
        .replace("fetch(false)", "fetch()");
    lower_source_in("en", &default_source, &["caller"]).expect("literal default can be deferred");
    let list_argument = r#"
fn fetch(list<signed> values, bool fail) async → signed ⇥ string {
    if fail { throw "bad" }
    return 42
}
fn caller(bool fail) async → signed ⇥ string {
    let _ pending ← fetch([1, 2], fail)
    let signed marker ← 1
    let signed value ↢ pending
    return value
}
main async {}
"#;
    lower_source_in("en", list_argument, &["caller"]).expect("list argument may cross an inert integer binding");
    let mixed_list = format!(
        "fn flag() → bool {{ return false }}\n{}",
        list_argument
            .replace("fetch([1, 2], fail)", "fetch([1, 2], flag())")
            .replace("let signed marker ← 1", "let bool marker ← flag()"),
    );
    with_lowered_in("en", &mixed_list, |lowered| {
        let caller = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| {
                function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "caller")
            })
            .expect("caller");
        let calls: Vec<_> = caller
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| {
                matches!(&statement.kind, MirStatementKind::Call { .. }).then_some(statement.span.start)
            })
            .collect();
        let argument = mixed_list.find("[1, 2], flag()").unwrap() + "[1, 2], ".len();
        let middle = mixed_list.find("marker ← flag()").unwrap() + "marker ← ".len();
        assert_eq!(calls, [argument as u32, middle as u32]);
    })
    .expect("mixed list and scalar arguments must be captured before effects");
    let mixed_default = mixed_list.replace("bool fail) async", "bool fail, bool other coalesce flag()) async");
    with_lowered_in("en", &mixed_default, |lowered| {
        let caller = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| {
                function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "caller")
            })
            .expect("caller");
        let calls: Vec<_> = caller
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| {
                matches!(&statement.kind, MirStatementKind::Call { .. }).then_some(statement.span.start)
            })
            .collect();
        let argument = mixed_default.find("[1, 2], flag()").unwrap() + "[1, 2], ".len();
        let default = mixed_default.find("coalesce flag()").unwrap() + "coalesce ".len();
        let middle = mixed_default.find("marker ← flag()").unwrap() + "marker ← ".len();
        assert_eq!(calls, [argument as u32, default as u32, middle as u32]);
    })
    .expect("scalar defaults must be captured after explicit mixed arguments");
    let nonliteral_list = mixed_list.replace("[1, 2]", "[1, iflag()]");
    let nonliteral_list = format!("fn iflag() → signed {{ return 2 }}\n{nonliteral_list}");
    let errors = lower_source_in("en", &nonliteral_list, &[])
        .expect_err("effectful list elements cannot be deferred across effects");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "unsupported_mir_lowering_async_value_carrier_not_yet")
    );
    let nested = integers.replace(
        "let signed value ↢ pending\n    return value",
        "{\n        let signed value ↢ pending\n        return value\n    }",
    );
    lower_source_in("en", &nested, &["caller"]).expect("stored await inside a lexical block should lower");
    let nested_effect = integers.replace(
        "number ← 99\n    let signed value ↢ pending\n    return value",
        "{\n        number ← 99\n        let signed value ↢ pending\n        return value\n    }",
    );
    lower_source_in("en", &nested_effect, &["caller"]).expect("capture must precede effects inside an adjacent block");
    let adjacent_list_block = list_argument.replace(
        "let signed marker ← 1\n    let signed value ↢ pending\n    return value",
        "{ let signed value ↢ pending return value }",
    );
    lower_source_in("en", &adjacent_list_block, &["caller"])
        .expect("non-scalar arguments may be awaited at the start of an adjacent block");
    let mutable_inert = list_argument.replace("let signed marker ← 1", "mut signed marker ← 1");
    lower_source_in("en", &mutable_inert, &["caller"]).expect("fresh mutable literal binding is inert");
    let literal_list_effect = format!(
        "fn middle_effect() → signed {{ return 1 }}\n{}",
        list_argument
            .replace("fetch([1, 2], fail)", "fetch([1, 2], false)")
            .replace("let signed marker ← 1", "let signed marker ← middle_effect()")
    );
    lower_source_in("en", &literal_list_effect, &["caller"]).expect("fresh literal list may cross an effect");
    let effectful_list = literal_list_effect.replace("[1, 2]", "[middle_effect(), 2]");
    let errors =
        lower_source_in("en", &effectful_list, &[]).expect_err("effectful list elements must not move across effects");
    assert!(
        errors
            .iter()
            .any(|e| e.issue == "unsupported_mir_lowering_async_value_carrier_not_yet")
    );
    let numeric_default =
        integers.replace("fn fetch(signed number)", "fn fetch(signed number, signed offset coalesce 7)");
    lower_source_in("en", &numeric_default, &["caller"])
        .expect("numeric literal default can be deferred across mutation");
    let effectful_default = format!(
        "fn default_flag() → bool {{ return false }}\n{}",
        default_source.replace("coalesce false", "coalesce default_flag()")
    );
    lower_source_in("en", &effectful_default, &["caller"])
        .expect("effectful default may cross an inert integer binding");
    let effectful_middle = effectful_default.replace("let signed marker ← 1", "let bool marker ← default_flag()");
    lower_source_in("en", &effectful_middle, &["caller"])
        .expect("scalar defaults should be captured before intervening effects");
    with_lowered_in("en", &effectful_middle, |lowered| {
        let caller = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| {
                function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "caller")
            })
            .expect("caller");
        let calls: Vec<_> = caller
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| {
                matches!(&statement.kind, MirStatementKind::Call { .. }).then_some(statement.span.start)
            })
            .collect();
        assert_eq!(calls.len(), 2, "default and intervening call must each execute once");
        let default_at = effectful_middle.find("coalesce default_flag()").unwrap() + "coalesce ".len();
        let middle_at = effectful_middle.find("marker ← default_flag()").unwrap() + "marker ← ".len();
        assert_eq!(calls, [default_at as u32, middle_at as u32]);
    })
    .expect("capture ordering should validate");
    let mixed = effectful_middle
        .replace(
            "fn fetch(bool fail coalesce default_flag())",
            "fn fetch(bool first, bool fail coalesce default_flag())",
        )
        .replace("fetch()", "fetch(default_flag())");
    with_lowered_in("en", &mixed, |lowered| {
        let caller = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| {
                function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "caller")
            })
            .expect("caller");
        let calls: Vec<_> = caller
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| {
                matches!(&statement.kind, MirStatementKind::Call { .. }).then_some(statement.span.start)
            })
            .collect();
        let explicit_at = mixed.find("fetch(default_flag())").unwrap() + "fetch(".len();
        let default_at = mixed.find("coalesce default_flag()").unwrap() + "coalesce ".len();
        let middle_at = mixed.find("marker ← default_flag()").unwrap() + "marker ← ".len();
        assert_eq!(calls, [explicit_at as u32, default_at as u32, middle_at as u32]);
    })
    .expect("explicit arguments must precede omitted defaults");
}

#[test]
fn reddet_failable_async_future_direct_await_lowers() {
    let source = include_str!("../../../../corpus/behavior/async-await/reddet-failable-await-future-runtime/main.fab");
    lower_source(corpus_body(source), &["caller"]).expect("directly awaited promise should lower");
}

#[test]
fn nested_failable_async_future_in_await_lowers() {
    let source = include_str!("../../../../corpus/behavior/async-await/nested-failable-promise-until-carrier/main.fab");
    lower_source(corpus_body(source).split("incipit fiet").next().unwrap(), &["consume"])
        .expect("nested promise should lower");
}

#[test]
fn stored_failable_async_ok_err_corpus_lowers() {
    let raw = include_str!("../../../../corpus/behavior/async-await/stored-failable-async-ok-err/main.fab");
    let source = corpus_body(raw);
    // Stand-in `console` in `with_lowered_in` does not register provider methods;
    // swap `console.out ⇇` to a local side-effect sink so every function and main
    // lowers and validates end-to-end while keeping effect ordering intact.
    let mut normalized = String::from("fn __sink(string msg) {}\n");
    for line in source.lines() {
        if line.contains("import from \"norma:console\"") {
            continue;
        }
        if let Some((indent, rest)) = line.split_once("console.out ⇇ ") {
            normalized.push_str(indent);
            normalized.push_str("__sink(");
            normalized.push_str(rest);
            normalized.push_str(")\n");
        } else {
            normalized.push_str(line);
            normalized.push('\n');
        }
    }
    with_lowered_in("en", &normalized, |lowered| {
        let char_snapshot = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| {
                function
                    .name
                    .is_some_and(|symbol| lowered.interner.resolve(symbol) == "char_snapshot")
            })
            .expect("char_snapshot");
        assert!(
            char_snapshot
                .blocks
                .iter()
                .any(|block| matches!(block.terminator.kind, MirTerminatorKind::Return(Some(_)))),
            "char_snapshot has no value return"
        );
        // Verify `value` is snapshotted into a temp before the mutation `value ← 'b'`
        // and that the replayed call to `fetch_char` reads that snapshot temp rather
        // than the mutated local.
        let value_local = char_snapshot
            .locals
            .iter()
            .find(|decl| {
                decl.name
                    .is_some_and(|name| lowered.interner.resolve(name) == "value")
            })
            .expect("value local")
            .id;
        let mut saw_assign_to_temp = false;
        let mut saw_assign_to_local = false;
        let mut saw_call_with_temp = false;
        let mut snapshot_temp = None;
        for block in &char_snapshot.blocks {
            for stmt in &block.statements {
                match &stmt.kind {
                    MirStatementKind::Assign {
                        place,
                        value: MirValue { kind: MirValueKind::Operand(MirOperand::Place(src)), .. },
                    } if matches!(place.base, MirPlaceBase::Temp(_))
                        && src.base == MirPlaceBase::Local(value_local) =>
                    {
                        assert!(!saw_assign_to_local, "snapshot must happen before mutation");
                        let MirPlaceBase::Temp(temp) = place.base else {
                            unreachable!();
                        };
                        snapshot_temp = Some(temp);
                        saw_assign_to_temp = true;
                    }
                    MirStatementKind::Assign { place, .. }
                        if place.base == MirPlaceBase::Local(value_local) && saw_assign_to_temp =>
                    {
                        saw_assign_to_local = true;
                    }
                    _ => {}
                }
            }
            if let MirTerminatorKind::TryCall { args, .. } = &block.terminator.kind {
                assert_eq!(args.len(), 1, "fetch_char takes one argument");
                assert_eq!(
                    snapshot_temp,
                    match &args[0] {
                        MirOperand::Temp(temp) => Some(*temp),
                        _ => None,
                    },
                    "fetch_char must receive the snapshot temp, got {args:?}"
                );
                saw_call_with_temp = true;
            }
        }
        assert!(
            saw_assign_to_temp && saw_assign_to_local && saw_call_with_temp,
            "expected snapshot ({saw_assign_to_temp}), mutation ({saw_assign_to_local}), call ({saw_call_with_temp}): {char_snapshot:#?}"
        );
    })
    .expect("stored-failable-async-ok-err must lower cleanly");

    // Also verify `ascii[1]` literal bindings are treated as inert across a deferred carrier.
    let inert_ascii = r#"
fn fetch(list<signed> values, bool fail) async → signed ⇥ string {
    if fail { throw "bad" }
    return 42
}
fn caller(bool fail) async → signed ⇥ string {
    let _ pending ← fetch([1, 2], fail)
    let ascii[1] marker ← 'a'
    let signed value ↢ pending
    return value
}
main async {}
"#;
    lower_source_in("en", inert_ascii, &["caller"]).expect("inert ascii[1] literal binding should be allowed");

    // And verify the unmodified corpus source has no E1829 / unresolved-local errors.
    let raw_result = with_lowered_in("en", source, |_| {});
    if let Err(errors) = raw_result {
        for err in &errors {
            assert_ne!(
                err.issue, "unsupported_mir_lowering_async_value_carrier_not_yet",
                "unexpected E1829 on unmodified fixture: {err:?}"
            );
            assert_ne!(
                err.issue, "unsupported_mir_lowering_path_that_does_not_resolve_to_a_local_value_not_yet",
                "unexpected unresolved local path on unmodified fixture: {err:?}"
            );
        }
    }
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
functio fetch() fiet → signatus ⇥ textus { redde 42 }
functio caller() fiet → signatus ⇥ textus {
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
fn load(signed x) async → signed ⇥ string {
    if x ≺ 0 { throw "neg" }
    return x
}

fn ping() async → signed {
    return 1
}

fn diverge() async → never ⇥ string {
    throw "boom"
}

class Loader {
    fn fetch(signed x) async → signed ⇥ string {
        if x ≺ 0 { throw "neg" }
        return x
    }
}

fn relay(signed x) async → signed ⇥ string {
    let signed ? ↢ load(x)
    let _ ? ↢ load(x)
    let signed ? ← await load(x)
    let _ ? ← await load(x)
    let signed ? ↢ ping()
    let Loader loader ← Loader {}
    let signed ? ↢ loader.fetch(x)
    return x
}

main async {
    do {
        let signed ? ↢ load(5)
        let signed ? ↢ load(-2)
        let _ ? ↢ load(-3)
        let signed ? ← await load(-4)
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
functio cadit_textum() → signatus ⇥ textus {
    iace "x"
}

functio cadit_indicem() → signatus ⇥ IndexFault {
    iace finge IndexFault.NegativeIndex
}

functio f() → signatus {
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

#[test]
fn failable_runtime_size_tensor_return_validates() {
    let source = include_str!("../../../../corpus/behavior/size-witness/failable-tensor-return/main.fab");
    lower_source_in("en", corpus_body(source), &[]).expect("failable runtime-sized return lowers");
}

#[test]
fn regex_conversion_in_mixed_error_handler_lowers() {
    let source = r#"
functio cadit_indicem() → signatus ⇥ IndexFault {
    iace finge IndexFault.NegativeIndex
}
functio f(textus pat) → signatus {
    fac {
        sit regex r ← pat ↦ regex
        redde cadit_indicem()
    } cape err {
        redde 0
    }
}
"#;
    lower_source(source, &["f"]).expect("regex text failure widens into the mixed catch");
}

#[test]
fn failable_promise_field_storage_lowers() {
    let source = include_str!("../../../../corpus/behavior/typecheck/accepts-failable-promise-field-storage/main.fab");
    with_lowered_in("la", corpus_body(source), |_| {})
        .unwrap_or_else(|errors| panic!("failable promise field MIR failed: {errors:?}"));
}
