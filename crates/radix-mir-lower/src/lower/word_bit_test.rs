//! Verify MIR lowering of all seven single-word bit methods to `MirIntrinsic::WordBit`.

use super::super::*;
use radix_hir::LibraryRegistry;
use radix_mir::{MirIntrinsic, MirStatementKind};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;
use radix_types::{BitsWidth, NumericWidth, Primitive, Type, WordBitOp};

fn lower_word_bit_source(source: &str, locale: &str) -> (MirProgram, TypeTable) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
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
        .unwrap_or_else(|errors| panic!("MIR lowering failed: {errors:?}"));
    let object =
        radix_mir_clif::emit_object(&lowered.validated, &lowered.interner).expect("CLIF object emission succeeds");
    assert!(!object.bytes.is_empty());
    (lowered.validated.program().clone(), analysis.types)
}

#[test]
fn word_bit_lowers_all_seven_ops_with_exact_result_types() {
    let source = r#"
functio f(i8 a, u32 b, bits[13] c, insignatus[24] d) → vacuum {
    varia u8 r_clz ← a.clz()
    varia u32 r_ctz ← b.ctz()
    varia bits[13] r_ones ← c.ones()
    varia i8 r_rotl ← a.rotl(9)
    varia u32 r_rotr ← b.rotr(5)
    varia insignatus[24] r_bswap ← d.bswap()
    varia bits[13] r_rev ← c.inverte()
    redde
}
"#;
    let (program, types) = lower_word_bit_source(source, "la");
    let mut seen: Vec<(WordBitOp, usize, Type)> = Vec::new();
    for func in &program.functions {
        for block in &func.blocks {
            for stmt in &block.statements {
                if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind
                    && let MirIntrinsic::WordBit(op) = call.intrinsic
                {
                    seen.push((op, call.args.len(), types.get(call.return_ty.semantic_id()).clone()));
                }
            }
        }
    }
    assert_eq!(
        seen,
        vec![
            (WordBitOp::Clz, 1, Type::SizedNumeric(Primitive::Int, NumericWidth::U8)),
            (WordBitOp::Ctz, 1, Type::SizedNumeric(Primitive::Int, NumericWidth::U32)),
            (WordBitOp::Ones, 1, Type::Bits(BitsWidth::Width(13))),
            (WordBitOp::Rotl, 2, Type::SizedNumeric(Primitive::Int, NumericWidth::I8)),
            (WordBitOp::Rotr, 2, Type::SizedNumeric(Primitive::Int, NumericWidth::U32)),
            (
                WordBitOp::Bswap,
                1,
                Type::SizedNumeric(Primitive::Int, NumericWidth::UnsignedBits(24))
            ),
            (WordBitOp::Reverse, 1, Type::Bits(BitsWidth::Width(13))),
        ]
    );
}
