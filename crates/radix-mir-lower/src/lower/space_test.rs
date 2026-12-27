use super::*;
use radix_hir::{HirItemKind, LibraryRegistry};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, SemanticResult,
    capability::FunctionProvenanceTable,
};
use radix_target::Target;
use radix_types::{AppliedArg, IndexExpr};

fn analyze_source_for_lowering(source: &str) -> (SemanticResult, radix_lexer::Interner) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    (analysis, parsed.interner)
}

fn space_def_id(analysis: &SemanticResult, interner: &radix_lexer::Interner, name: &str) -> DefId {
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    hir.items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if interner.resolve(space.name) == name => Some(item.def_id),
            _ => None,
        })
        .unwrap_or_else(|| panic!("space `{name}` not found"))
}

#[test]
fn lowering_descriptor_reuses_shared_decoding_and_membership_without_product_table() {
    let (mut analysis, interner) = analyze_source_for_lowering(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 2, 4]

    without edge ≡ 4 and channels ≡ 2
    with edge * 2 ≼ Side
}

space Patch16 = Patch<size 16>

space OrderedList {
    axis i32 x ∈ [10, 3, -5]
    axis size y ∈ [8, 2]
}

space EmptyAxis {
    axis size x ∈ 0 ‥ 0
    axis size y ∈ [1, 2]
}

space TwelveByTen {
    axis size a0 ∈ 0 ‥ 10
    axis size a1 ∈ 0 ‥ 10
    axis size a2 ∈ 0 ‥ 10
    axis size a3 ∈ 0 ‥ 10
    axis size a4 ∈ 0 ‥ 10
    axis size a5 ∈ 0 ‥ 10
    axis size a6 ∈ 0 ‥ 10
    axis size a7 ∈ 0 ‥ 10
    axis size a8 ∈ 0 ‥ 10
    axis size a9 ∈ 0 ‥ 10
    axis size a10 ∈ 0 ‥ 10
    axis size a11 ∈ 0 ‥ 10
}
"#,
    );

    let hir = analysis.hir.as_ref().expect("HIR");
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
        interner: &interner,
    };

    // 1. Patch16 via AnalyzedModuleApplicationView.
    let patch16_id = space_def_id(&analysis, &interner, "Patch16");
    let p16 = SpaceLoweringDescriptor::from_analyzed_unit(view, patch16_id)
        .expect("Patch16 registered")
        .expect("Patch16 descriptor");
    assert_eq!(p16.rank(), 2);
    assert_eq!(p16.extents(), &[3, 3]);
    assert_eq!(p16.dense_strides(), &[3, 1]);
    assert_eq!(p16.capacity(), 9);
    assert!(p16.requires_membership_guard());
    assert!(!p16.is_constantly_false);

    // Dense position 4 is masked out; dense position 5 maps to [1, 2] -> (4, 4) -> MemberOrdinal(4).
    let pt4 = p16.decode_dense_position(DensePosition(4)).unwrap();
    assert_eq!(pt4.axis_indices, vec![1, 1]);
    assert_eq!(pt4.coordinates, vec![SpaceAxisValue::Int(4), SpaceAxisValue::Int(2)]);
    assert!(!pt4.is_member);
    assert_eq!(
        p16.dense_position_to_member_ordinal(DensePosition(4))
            .unwrap(),
        None
    );

    let pt5 = p16.decode_dense_position(DensePosition(5)).unwrap();
    assert_eq!(pt5.axis_indices, vec![1, 2]);
    assert_eq!(pt5.coordinates, vec![SpaceAxisValue::Int(4), SpaceAxisValue::Int(4)]);
    assert!(pt5.is_member);
    assert_eq!(
        p16.dense_position_to_member_ordinal(DensePosition(5))
            .unwrap(),
        Some(MemberOrdinal(4))
    );
    assert_eq!(
        p16.member_ordinal_to_dense_position(MemberOrdinal(4))
            .unwrap(),
        DensePosition(5)
    );
    assert_eq!(
        p16.encode_coordinates(&[SpaceAxisValue::Int(4), SpaceAxisValue::Int(4)])
            .unwrap(),
        DensePosition(5)
    );
    assert!(!p16.check_membership_indices(&[1, 1]).unwrap());
    assert!(
        p16.check_membership_coords(&[SpaceAxisValue::Int(4), SpaceAxisValue::Int(4)])
            .unwrap()
    );

    // 2. Nonconsecutive descending list preserves authored order.
    let ordered_id = space_def_id(&analysis, &interner, "OrderedList");
    let ordered = SpaceLoweringDescriptor::from_analyzed_unit(view, ordered_id)
        .expect("OrderedList registered")
        .expect("OrderedList descriptor");
    assert!(!ordered.requires_membership_guard());
    assert_eq!(ordered.first_position(), Some(DensePosition(0)));
    assert_eq!(ordered.last_position(), Some(DensePosition(5)));
    assert_eq!(
        ordered
            .decode_dense_position(DensePosition(4))
            .unwrap()
            .coordinates,
        vec![SpaceAxisValue::Int(-5), SpaceAxisValue::Int(8)]
    );

    // 3. Empty domain.
    let empty_id = space_def_id(&analysis, &interner, "EmptyAxis");
    let empty = SpaceLoweringDescriptor::from_analyzed_unit(view, empty_id)
        .expect("EmptyAxis registered")
        .expect("EmptyAxis descriptor");
    assert!(empty.is_empty());
    assert_eq!(empty.first_position(), None);
    assert_eq!(empty.last_position(), None);
    assert_eq!(
        empty.decode_dense_position(DensePosition(0)),
        Err(SpaceDecodeError::EmptyDomain)
    );

    // 4. Unconstrained 10^12 domain works without product materialization.
    let big_id = space_def_id(&analysis, &interner, "TwelveByTen");
    let big = SpaceLoweringDescriptor::from_analyzed_unit(view, big_id)
        .expect("TwelveByTen registered")
        .expect("TwelveByTen descriptor");
    assert_eq!(big.capacity(), 1_000_000_000_000);
    assert!(!big.requires_membership_guard());
    assert_eq!(
        big.dense_position_to_member_ordinal(DensePosition(999_999_999_999))
            .unwrap(),
        Some(MemberOrdinal(999_999_999_999))
    );

    // 5. Specialize SpaceRef::Specialize via SpaceLoweringDescriptor::from_space_ref.
    let patch_base_id = space_def_id(&analysis, &interner, "Patch");
    let six = analysis.types.intern_index(IndexExpr::Literal(6));
    let patch6_ref =
        SpaceRef::Specialize { base: Box::new(SpaceRef::Named(patch_base_id)), args: vec![AppliedArg::Size(six)] };
    let patch6 = SpaceLoweringDescriptor::from_space_ref(&patch6_ref, &mut analysis.types)
        .unwrap()
        .unwrap();
    assert!(patch6.check_membership_indices(&[0, 2]).unwrap());
    assert!(!patch6.check_membership_indices(&[1, 0]).unwrap());

    // Unspecialized Patch<size Side> fails closed with SymbolicDomain.
    assert_eq!(
        SpaceLoweringDescriptor::from_space_def(patch_base_id, &analysis.types),
        Some(Err(SpaceDecodeError::SymbolicDomain))
    );
}
