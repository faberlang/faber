//! End-to-end MIR lowering of aligned range lockstep walks from Faber source.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

/// Lower one behavior case body through parse, semantic analysis, MIR lowering,
/// and MIR validation, then hand the validated program to `inspect`. Requires an
/// analysis success and no lowering errors.
fn with_lowered_case<R>(source: &str, locale: &str, inspect: impl FnOnce(&ValidatedMir<'_>) -> R) -> R {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack");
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
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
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
        .unwrap_or_else(|errors| panic!("aligned range lockstep MIR failed: {errors:?}"));
    let capability = radix_mir_clif::capability::classify_with_interner(
        lowered.validated.program(),
        &analysis.types,
        &parsed.interner,
    );
    assert!(
        matches!(capability, radix_types::vocabulary::Lowerability::Capable),
        "CLIF capability: {capability:?}"
    );
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .any(|function| function.blocks.len() > 1),
        "the aligned walks lowered to control flow"
    );
    inspect(&lowered.validated)
}

/// Lower one behavior case body through parse, semantic analysis, MIR lowering,
/// and MIR validation. Requires an analysis success and no lowering errors.
fn lower_case(source: &str, locale: &str) {
    with_lowered_case(source, locale, |_| ());
}

#[test]
fn range_lockstep_walks_lower_through_the_pipeline() {
    let source = include_str!("../../../../corpus/behavior/lockstep/range-heads-walk-one-shared-index/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("behavior case has a Faber source section");
    lower_case(body, "en");
}

#[test]
fn range_head_sugar_english_lowers_through_the_pipeline() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-en/range-head-sugar-en.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("Faber source section");
    lower_case(body, "en");
}

#[test]
fn range_head_sugar_latin_lowers_through_the_pipeline() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-la/range-head-sugar-la.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("Faber source section");
    lower_case(body, "la");
}

/// The same Latin reference case, run through the shared MIR interpreter, prints
/// exactly the stdout its corpus oracle declares: the `ante`/`usque` heads, `per`
/// steps, `cum` lockstep and explicit `ab` walks keep their asserted values.
#[test]
fn range_head_sugar_latin_reference_case_prints_its_declared_stdout() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-la/range-head-sugar-la.fab");
    let (body, oracle) = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("case declares its Faber source and stdout");
    let printed = with_lowered_case(body, "la", |validated| {
        let mut host = radix_mir_interpreter::BufferHost::default();
        radix_mir_interpreter::run_entry(validated, &mut host)
            .unwrap_or_else(|errors| panic!("the Latin range-head-sugar case failed: {errors:?}"));
        host.stdout_lines
    });
    assert_eq!(format!("{}\n", printed.join("\n")), oracle);
}

#[test]
fn range_head_sugar_lockstep_control_flow_reaches_clif_capability() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-en/mir-implied-lockstep.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("Faber source section");
    lower_case(body, "en");
}

#[test]
fn range_lockstep_refuses_overflowing_indexed_offsets() {
    for head in [
        "range -9223372036854775807 … 9223372036854775807 step 9223372036854775807 with -9223372036854775807 … 9223372036854775807 step 9223372036854775807",
        "range 9223372036854775807 … -9223372036854775807 step 9223372036854775807 with 9223372036854775807 … -9223372036854775807 step 9223372036854775807",
        "range -10 … 10 step 10 with -9223372036854775807 … 9223372036854775807 step 9223372036854775807",
    ] {
        let source = format!("main {{ for {head} let a with b {{ print a, b }} }}");
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
        assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
        assert!(analysis.success(), "{:?}", analysis.diagnostics);
        let libraries = LibraryRegistry::default();
        let function_facts = FunctionFactTable::default();
        let resolved_uses = ResolvedUseIndex::default();
        let qualified_identities = QualifiedIdentityTable::default();
        let provenance = FunctionProvenanceTable::default();
        let display_tokens = DisplayTokens::latin();
        let view = AnalyzedModuleApplicationView {
            stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
            hir: analysis.hir.as_ref().unwrap(),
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
        let errors = match lower_analyzed_unit(view, MirLoweringOptions::default()) {
            Ok(_) => panic!("overflowing offset must be refused"),
            Err(errors) => errors,
        };
        assert!(
            errors.iter().any(|error| error.issue
                == "unsupported_mir_lowering_iteration_lockstep_range_member_before_mir_lowering_not_yet"),
            "{errors:?}"
        );
    }
    lower_case(
        "main { for range -10 … 10 step 10 with 10 … -10 step 10 let a with b { print a, b } }",
        "en",
    );
    lower_case(
        "main { for range -9223372036854775807 … 0 step 9223372036854775807 with 0 … 9223372036854775807 step 9223372036854775807 let a with b { print a, b } }",
        "en",
    );
    lower_case(
        "main { for exclusive -1 step 9223372036854775807 with inclusive -1 step 9223372036854775807 let a with b { print a, b } }",
        "en",
    );
}

#[test]
fn invalid_lockstep_stride_does_not_suppress_dynamic_axis_in_pipeline() {
    for (source, expected) in [
        (
            "main { let int n ← 3
 for exclusive 0 step -2 with exclusive n let a with b { print a, b } }",
            "unsupported_mir_lowering_iteration_lockstep_range_bound_before_mir_lowering_not_yet",
        ),
        (
            "main { let int n ← 3
 for exclusive 0 step -2 with exclusive 3 step n let a with b { print a, b } }",
            "unsupported_mir_lowering_iteration_lockstep_range_stride_before_mir_lowering_not_yet",
        ),
    ] {
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
        assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
        assert!(analysis.success(), "{:?}", analysis.diagnostics);
        let libraries = LibraryRegistry::default();
        let function_facts = FunctionFactTable::default();
        let resolved_uses = ResolvedUseIndex::default();
        let qualified_identities = QualifiedIdentityTable::default();
        let provenance = FunctionProvenanceTable::default();
        let display_tokens = DisplayTokens::latin();
        let view = AnalyzedModuleApplicationView {
            stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
            hir: analysis.hir.as_ref().unwrap(),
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
        let errors = match lower_analyzed_unit(view, MirLoweringOptions::default()) {
            Ok(_) => panic!("a later dynamic axis must not be skipped"),
            Err(errors) => errors,
        };
        assert!(errors.iter().any(|error| error.issue == expected), "{errors:?}");
    }
}

#[test]
fn decimal_comparison_integer_literal_uses_scaled_carrier() {
    let source = r"
incipit {
    varia d64 a ← 1.0
    varia numerus n ← 1
    nota a ≅ 1
    nota 1 ≅ a
    nota a ≅ n
    si a ≅ 1.0 { nota a }
}
";
    with_lowered_case(source, "la", |mir| {
        let dump = dump_program(mir.program());
        assert_eq!(dump.matches("const int 100000000").count(), 4, "{dump}");
        assert!(dump.contains("_0 == _1"), "{dump}");
    });
}

/// dec1 (ruling 22): a `d64` compares on its true value against a written constant of
/// either numeric family and against a float/integer variable. The written constant joins
/// the decimal at its scale-8 carrier; integer and decimal literals share that carrier.
#[test]
fn decimal_comparison_keeps_exact_value_for_float_and_integer_peers() {
    let source = r"
incipit {
    varia d64 a ← 4.2
    varia fractus f ← 4.2
    varia numerus n ← 4
    nota a ≅ 4.2
    nota a ≅ f
    nota a ≺ f
    nota a ≅ 4
    varia d64 b ← 1.0
    nota b ≅ 1
    nota 1 ≅ b
    varia numerus m ← 1
    nota b ≅ m
    nota m ≅ b
    nota b ≅ n
    nota n ≻ b
    si a ≅ 4.2 { nota 1 }
}
";
    let (printed, dump) = with_lowered_case(source, "la", |validated| {
        let dump = dump_program(validated.program());
        let mut host = radix_mir_interpreter::BufferHost::default();
        radix_mir_interpreter::run_entry(validated, &mut host)
            .unwrap_or_else(|errors| panic!("the decimal comparison case failed: {errors:?}"));
        (host.stdout_lines, dump)
    });
    // 4.2 ≅ 4.2 at the carrier, 4.2 < the nearest f64, 1.0 ≅ 1 in both operand orders,
    // 1.0 ≅ an equal-valued integer variable in both operand orders, 1.0 ≠ 4 as a value,
    // and the `si` sees the same exact equality.
    assert_eq!(
        printed,
        [
            "verum", "falsum", "verum", "falsum", "verum", "verum", "verum", "verum", "falsum", "verum", "1"
        ]
    );
    // The written 4.2 beside `d64` is already the scale-8 carrier 420000000: the variable's
    // store and both comparisons (the `≅ 4.2` and the `si`) read that one exact value.
    assert_eq!(dump.matches("const int 420000000").count(), 3, "{dump}");
    // Integer literals are lowered directly as scale-8 decimal carriers.
    assert_eq!(dump.matches("runtime convert runtime").count(), 0, "{dump}");
    // Variable peers keep the exact cross-carrier comparison instead of a scaled join.
    assert!(dump.contains("== _1"), "float variable compared directly: {dump}");
    assert!(dump.contains("< _1"), "float variable ordered directly: {dump}");
    assert!(dump.contains("== _2"), "integer variable compared directly: {dump}");
}

#[test]
fn decimal_arithmetic_reference_lowering() {
    let case = include_str!("../../../../corpus/reference/operator-group/d64-arithmetic/arithmetic.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout\n")
        .unwrap()
        .0;
    with_lowered_case(source, "en", |mir| {
        let dump = dump_program(mir.program());
        assert!(dump.contains("_7 = const int 500000000"), "{dump}");
        assert!(dump.contains("_0 + const int 100000000"), "{dump}");
        assert!(dump.contains("_0 * const int 200000000"), "{dump}");
        assert!(dump.contains("const int 420000000"), "{dump}");
    });
}

#[test]
fn decimal_integer_literals_keep_sign_and_plain_integer_peers() {
    let source = r"
main {
    let d64 a ← -5
    let int n ← 5
    print a ≅ -5
    print a ≅ n
    print a + 0
    if true { print a }
}
";
    with_lowered_case(source, "en", |mir| {
        let dump = dump_program(mir.program());
        assert_eq!(dump.matches("const int -500000000").count(), 2, "{dump}");
        assert!(dump.contains("_1 = const int 5"), "{dump}");
        assert!(dump.contains("_0 == _1"), "{dump}");
        assert!(dump.contains("_0 + const int 0"), "{dump}");
    });
}
