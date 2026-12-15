#![cfg(feature = "private-tests")]
//! MIR lowering and CLIF JIT verification for `.finite()`, `.infinite()`, and
//! `.nan()` on OCP exponent-only parameterized floats (`M == 0`, e.g.
//! `float[0, 8, 0]` / `UE8M0` and signed `float[1, E, 0]`).

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::AnalysisStamp;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

fn with_lowered<T>(source: &str, locale: &str, test: impl FnOnce(LoweredMirUnit<'_>) -> T) -> T {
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
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens {
        true_: "true".to_owned(),
        false_: "false".to_owned(),
        none: "none".to_owned(),
        tuple: "tuple".to_owned(),
    };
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("lowered MIR");
    test(lowered)
}

#[test]
fn exponent_only_mir_avoids_infinity_literal_and_absolute_call() {
    let source = r"
type Scale = float[0, 8, 0]

fn check_ue8m0(float[0, 8, 0] x) → bool {
    let bool f ← x.finite()
    let bool i ← x.infinite()
    let bool n ← x.nan()
    return f and ¬ i and ¬ n
}

fn check_signed(float[1, 8, 0] x) → bool {
    let bool f ← x.finite()
    let bool i ← x.infinite()
    let bool n ← x.nan()
    return f and ¬ i and ¬ n
}

fn check_alias(Scale x) → bool {
    return x.finite() and ¬ x.infinite() and ¬ x.nan()
}

fn check_policies(saturating<float[0, 8, 0]> s, trapping<float[0, 8, 0]> t) → bool {
    return s.finite() and ¬ s.infinite() and ¬ s.nan() and t.finite() and ¬ t.infinite() and ¬ t.nan()
}

main {}
";
    with_lowered(source, "en", |lowered| {
        let program = lowered.validated.program();
        let mut eq_count = 0usize;
        let mut ne_count = 0usize;
        for function in &program.functions {
            for block in &function.blocks {
                for statement in &block.statements {
                    match &statement.kind {
                        MirStatementKind::RuntimeCall { call, .. } => {
                            assert!(
                                !matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::Absolute)),
                                "exponent-only classification must not lower through Absolute"
                            );
                        }
                        MirStatementKind::Assign { value, .. } => match &value.kind {
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(v))) => {
                                assert!(!v.is_infinite(), "exponent-only classification must not materialize infinity");
                            }
                            MirValueKind::Binary { op: MirBinOp::Eq, .. } => eq_count += 1,
                            MirValueKind::Binary { op: MirBinOp::NotEq, .. } => ne_count += 1,
                            _ => {}
                        },
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(eq_count, 5, "five .finite() calls should lower to Eq");
        assert_eq!(ne_count, 5, "five .nan() calls should lower to NotEq");
    });
}
