//! Verify zero-copy text and ASCII byte-view MIR lowering and CLIF object emission.

use super::super::*;
use radix_hir::LibraryRegistry;
use radix_mir::{MirIntrinsic, MirStatementKind};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;
use radix_types::{BitsWidth, SemanticMutability, Type};

fn lower_and_emit(
    source: &str,
    locale: &str,
    inspect_object: impl FnOnce(&[u8]),
    inspect_mir: impl FnOnce(&MirProgram, &TypeTable),
) {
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
    let object = radix_mir_clif::emit_object(&lowered.validated, &lowered.interner).expect("CLIF object");
    assert!(!object.bytes.is_empty());
    inspect_object(&object.bytes);
    inspect_mir(lowered.validated.program(), &analysis.types);
}

#[test]
fn text_bytes_view_lowers_to_borrowed_mir_and_zero_copy_clif_object() {
    let cases = [
        (
            r#"
main {
    let string empty ← ""
    let string text ← "Aé"
    let ascii plain ← 'abc'
    let ref list<b8> a ← empty.bytes()
    let ref list<b8> b ← text.bytes()
    let ref list<b8> c ← plain.bytes()
    let signed total ← a.length() + b.length() + (b[1] ↦ u8 ↦ signed) + (c[1] ↦ u8 ↦ signed)
    if total ≡ 0 { }
}
"#,
            "en",
            3usize,
        ),
        (
            r#"
main {
    let string<size 8> text ← "Aé" ↦ string<size 8>
    let ascii<size 8> plain ← 'abc'
    let ref list<b8> a ← text.bytes()
    let ref list<b8> b ← plain.bytes()
    let signed total ← a.length() + (a[2] ↦ u8 ↦ signed) + (b[1] ↦ u8 ↦ signed) + text.length()
    if total ≡ 0 { }
}
"#,
            "en",
            2usize,
        ),
        (
            r#"
fn view(ref string text) → ref list<b8> {
    return text.bytes()
}
main {
    let string text ← "abc"
    let ref list<b8> bytes ← view(ref text)
    let signed total ← bytes.length() + (bytes[1] ↦ u8 ↦ signed) + text.length()
    if total ≡ 0 { }
}
"#,
            "en",
            1usize,
        ),
        (
            r#"
functio lege(de textus text) → de lista<b8> {
    redde text.octeti()
}
incipit {
    varia textus text ← "abc"
    de lista<b8> view ← lege(de text)
    sit signatus total ← view.longitudo() + (view[1] ↦ u8 ↦ signatus)
    si total ≡ 0 { }
}
"#,
            "la",
            1usize,
        ),
    ];

    for (source, locale, expected_count) in cases {
        lower_and_emit(
            source,
            locale,
            |object| {
                use radix_mir_clif::abi;
                let imports = |name: &str| {
                    object
                        .windows(name.len())
                        .any(|window| window == name.as_bytes())
                };
                assert!(imports(abi::BYTE_LIST_GET.name), "expected checked byte indexing import");
                assert!(imports(abi::BYTE_LIST_LEN.name), "expected borrowed byte-list length import");
                assert!(
                    !imports(abi::LIST_RANGE.name),
                    "text byte view must not materialize via list range"
                );
                assert!(!imports(abi::LIST_NEW.name), "text byte view must not allocate a byte list");
            },
            |program, types| {
                let mut found = 0usize;
                for function in &program.functions {
                    for block in &function.blocks {
                        for statement in &block.statements {
                            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                                continue;
                            };
                            if matches!(call.intrinsic, MirIntrinsic::TextBytesView) {
                                found += 1;
                                assert_eq!(call.args.len(), 1);
                                assert!(matches!(
                                    types.get(call.return_ty.semantic_id()),
                                    Type::Ref(SemanticMutability::Immutable, inner)
                                        if matches!(
                                            types.get(*inner),
                                            Type::Array(elem)
                                                if matches!(types.get(*elem), Type::Bits(BitsWidth::B8))
                                        )
                                ));
                            }
                        }
                    }
                }
                assert_eq!(found, expected_count);
            },
        );
    }
}
