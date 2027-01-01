use super::*;
use radix_hir::{HirItemKind, LibraryRegistry};
use radix_mir::MirCallee;
use radix_mir::MirCollectionOp;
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

pub(in crate::lower) fn try_lower_source_to_mir(
    source: &str,
    options: crate::lower::MirLoweringOptions,
) -> Result<crate::lower::LoweredMirUnit<'static>, Vec<MirError>> {
    try_lower_source_to_mir_with_mapping(source, options, None)
}

fn try_lower_source_to_mir_with_mapping(
    source: &str,
    options: crate::lower::MirLoweringOptions,
    mapping_name: Option<&str>,
) -> Result<crate::lower::LoweredMirUnit<'static>, Vec<MirError>> {
    try_lower_source_to_mir_with_analysis_edit(source, options, |analysis, interner| {
        if let Some(name) = mapping_name {
            let id = space_def_id(analysis, interner, name);
            analysis.types.register_space_mapping(
                id,
                radix_types::space::SpaceMappingSpec {
                    type_param_names: vec![],
                    domain: radix_types::SpaceRef::Named(id),
                    codomain: radix_types::SpaceRef::Named(id),
                    alias: None,
                },
            );
        }
    })
}

fn try_lower_source_to_mir_with_analysis_edit(
    source: &str,
    options: crate::lower::MirLoweringOptions,
    edit: impl FnOnce(&mut SemanticResult, &radix_lexer::Interner),
) -> Result<crate::lower::LoweredMirUnit<'static>, Vec<MirError>> {
    use crate::lower::lower_analyzed_unit;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let mut analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);

    edit(&mut analysis, &parsed.interner);

    let analysis_box = Box::leak(Box::new(analysis));
    let interner_box = Box::leak(Box::new(parsed.interner));
    let libraries = Box::leak(Box::new(LibraryRegistry::default()));
    let function_facts = Box::leak(Box::new(FunctionFactTable::default()));
    let resolved_uses = Box::leak(Box::new(ResolvedUseIndex::default()));
    let qualified_identities = Box::leak(Box::new(QualifiedIdentityTable::default()));
    let provenance = Box::leak(Box::new(FunctionProvenanceTable::default()));
    let display_tokens = Box::leak(Box::new(DisplayTokens::latin()));
    let hir = analysis_box.hir.as_ref().expect("analyzed HIR");
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis_box.types,
        shape_obligations: &analysis_box.shape_obligations,
        kernel_requirements: &analysis_box.kernel_requirements,
        kernel_eligibility: &analysis_box.kernel_eligibility,
        tensor_edge_policies: &analysis_box.tensor_edge_policies,
        resolver: &analysis_box.resolver,
        annotation_contracts: &analysis_box.annotation_contracts,
        libraries,
        function_facts,
        resolved_uses,
        qualified_identities,
        package_import_identities: None,
        provenance,
        radix_lanes: &analysis_box.radix_lanes,
        gpu_builtins: &analysis_box.gpu_builtins,
        cli_program: None,
        display_tokens,
        interner: interner_box,
    };
    lower_analyzed_unit(view, options)
}

pub(in crate::lower) fn lower_source_to_mir(source: &str) -> crate::lower::LoweredMirUnit<'static> {
    try_lower_source_to_mir(source, crate::lower::MirLoweringOptions::default()).expect("MIR lowering")
}

#[test]
fn virtual_space_reduction_builds_source_free_grid() {
    let unit = lower_source_to_mir(
        r#"
space Values { axis u32 x ∈ [1, 2, 3] without x ≡ 2 }
@ kernel
@ public
fn total() → u32 {
    return reduce via sum from Values at [i] thread lane let p { return p.x }
}
"#,
    );
    assert!(matches!(
        radix_mir::sexp::serde_codec::decode_arena_validated(
            "(mir (schema 4))",
            radix_mir::MirValidationContext::new(unit.validated.validation().types.as_table()),
        ),
        Err(radix_mir::sexp::serde_codec::ValidatedDocumentError::Document(
            radix_mir::sexp::serde_codec::DocumentError::Envelope(radix_mir::sexp::EnvelopeError::UnsupportedSchema(4))
        ))
    ));
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &unit.validated,
        &unit.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &unit.device_function_metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("virtual device program");
    assert_eq!(emissions.len(), 1);
    assert!(matches!(&device.kernels[0].plan,
        radix_kir_lower::CollectionKernelPlan::GridReduce { source_resource: None, virtual_extents: Some(extents), .. }
        if extents == &[3]));
    let target = radix_kir::Target::metal();
    let programs = radix_kir_lower::profile::lower_kernel(
        &unit.validated,
        &unit.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &target,
        radix_kir::Determinism::Bounded,
    )
    .expect("source-free KIR");
    assert_eq!(programs.len(), 1);
    use radix_kir::printer::Printer as _;
    let printed = faber_emit_metal::kir::MetalPrinter
        .print(&programs[0], &target)
        .expect("Metal emission");
    let metal = printed.artifact.text().expect("Metal text");
    println!("{metal}");
    assert!(!metal.contains("virtual_points"), "{metal}");
}

#[test]
fn virtual_space_size_method_lowers_both_sum_spellings() {
    let unit = lower_source_to_mir(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
    fn samples() → size ∴ edge * edge * channels
}
space Patches = Patch<size 16>
@ kernel
@ public
fn glyph() → u64 {
    return ∑ from Patches at [i, j] thread lane let p ∴ p.samples()
}
@ kernel
@ public
fn word() → u64 {
    return reduce via sum from Patches at [i, j] thread lane let p ∴ p.samples()
}
"#,
    );
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &unit.validated,
        &unit.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &unit.device_function_metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("size device program");
    assert_eq!(device.kernels.len(), 2);
    for kernel in &device.kernels {
        let emission = emissions
            .iter()
            .find(|emission| emission.function.id == kernel.function)
            .expect("emission");
        for target in [radix_kir::Target::cranelift(), radix_kir::Target::metal()] {
            let programs = radix_kir_lower::profile::lower_kernel(
                &unit.validated,
                &unit.device_function_metadata,
                kernel,
                emission,
                &target,
                radix_kir::Determinism::Bounded,
            )
            .expect("size KIR");
            assert_eq!(programs.len(), 1);
            if target.kind == radix_kir::TargetKind::Cranelift {
                assert_eq!(run_virtual_u64(&programs[0], None), 624, "{}", kernel.entry);
            } else {
                use radix_kir::printer::Printer as _;
                let program = &programs[0];
                assert_eq!(program.stages.len(), 2);
                assert_eq!(program.scratch.len(), 1);
                let extents = radix_kir::NamedExtents::new();
                let scratch = program
                    .scratch
                    .iter()
                    .find(|scratch| scratch.name == "virtual_partials")
                    .expect("virtual_partials scratch");
                assert_eq!(scratch.elem, radix_kir::Type::Scalar(radix_kir::ScalarType::U64));
                assert_eq!(
                    scratch.len.eval(&extents).unwrap() * u64::from(radix_kir::ScalarType::U64.size_bytes()),
                    8
                );
                assert!(!program.scratch.iter().any(|scratch| {
                    scratch.name == "virtual_terms"
                        || scratch.name == "virtual_membership"
                        || scratch.name.contains("point")
                }));
                let printed = faber_emit_metal::kir::MetalPrinter
                    .print(&programs[0], &target)
                    .expect("size Metal");
                let metal = printed.artifact.text().unwrap();
                assert!(!metal.contains("virtual_terms"), "{metal}");
                assert!(!metal.contains("virtual_membership"), "{metal}");
                assert!(metal.contains("threadgroup_barrier"), "{metal}");
                println!("{} scratch: {:?}\n{}", kernel.entry, programs[0].scratch, metal);
            }
        }
    }
}

#[test]
fn virtual_space_range_sum_fuses_and_executes_across_workgroups() {
    let unit = lower_source_to_mir(
        r#"
space Values { axis u32 x ∈ 0 ‥ 1025 }
@ kernel
@ public
fn total() → u64 {
    return reduce via sum from Values at [i] thread lane let p ∴ p.x
}
"#,
    );
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &unit.validated,
        &unit.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &unit.device_function_metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("range device program");
    for target in [radix_kir::Target::cranelift(), radix_kir::Target::metal()] {
        let programs = radix_kir_lower::profile::lower_kernel(
            &unit.validated,
            &unit.device_function_metadata,
            &device.kernels[0],
            &emissions[0],
            &target,
            radix_kir::Determinism::Bounded,
        )
        .expect("range KIR");
        let program = &programs[0];
        assert!(
            !program
                .scratch
                .iter()
                .any(|scratch| scratch.name == "virtual_terms"),
            "{}",
            radix_kir::dump::dump(program)
        );
        if target.kind == radix_kir::TargetKind::Cranelift {
            assert_eq!(run_virtual_u64(program, None), 524_800);
        } else {
            use radix_kir::printer::Printer as _;
            let printed = faber_emit_metal::kir::MetalPrinter
                .print(program, &target)
                .expect("range Metal");
            let metal = printed.artifact.text().expect("Metal text");
            println!("{metal}");
            assert!(!metal.contains("virtual_terms"), "{metal}");
        }
    }
}

#[test]
fn virtual_space_filter_guards_faulting_terms() {
    let unit = lower_source_to_mir(
        r#"
space Values { axis u32 x ∈ [1, 2, 3] without x ≡ 2 }
@ kernel
@ public
fn filtered(tensor<u32, [1]> table) → u64 {
    return reduce via sum from Values at [i] thread lane let p if p.x ≻ 1 ∴ table[[3 - p.x]]
}
"#,
    );
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &unit.validated,
        &unit.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &unit.device_function_metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("filtered device program");
    let programs = radix_kir_lower::profile::lower_kernel(
        &unit.validated,
        &unit.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &radix_kir::Target::cranelift(),
        radix_kir::Determinism::Bounded,
    )
    .expect("filtered KIR");
    assert_eq!(run_virtual_u64(&programs[0], Some(5)), 5);
}

#[test]
fn virtual_space_all_excluded_extremum_preserves_absence() {
    let unit = lower_source_to_mir(
        r#"
space NoMembers { axis u32 x ∈ [1, 2] without x ≻ 0 }
@ kernel
@ public
fn maximum() → u32 ∪ none {
    return reduce via max from NoMembers at [i] thread lane let p ∴ p.x
}
"#,
    );
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &unit.validated,
        &unit.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &unit.device_function_metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("extremum device program");
    let programs = radix_kir_lower::profile::lower_kernel(
        &unit.validated,
        &unit.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &radix_kir::Target::cranelift(),
        radix_kir::Determinism::Bounded,
    )
    .expect("extremum KIR");
    let (payload, presence) = run_virtual_cell(&programs[0], None, 4, 0xdead_beef);
    assert_eq!(presence, 0);
    assert_eq!(payload, 0xdead_beef);
}

#[test]
fn virtual_space_extrema_coalesce_only_when_unseen() {
    let unit = lower_source_to_mir(
        r#"
space Values { axis u32 x ∈ [1, 2, 3] without x ≡ 2 }
@ kernel
@ public
fn empty() → u32 {
    return reduce via max from Values at [i] thread lane let p if p.x ≻ 3 { return p.x } coalesce 7
}
@ kernel
@ public
fn present() → u32 {
    return reduce via max from Values at [i] thread lane let p if p.x ≻ 0 { return p.x } coalesce 7
}
"#,
    );
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &unit.validated,
        &unit.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &unit.device_function_metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("coalesce device program");
    assert_eq!(device.kernels.len(), 2);
    for kernel in &device.kernels {
        let emission = emissions
            .iter()
            .find(|emission| emission.function.id == kernel.function)
            .expect("emission");
        let programs = radix_kir_lower::profile::lower_kernel(
            &unit.validated,
            &unit.device_function_metadata,
            kernel,
            emission,
            &radix_kir::Target::cranelift(),
            radix_kir::Determinism::Bounded,
        )
        .expect("coalesce KIR");
        let (payload, _) = run_virtual_cell(&programs[0], None, 4, 0xdead_beef);
        let function = unit
            .validated
            .program()
            .functions
            .iter()
            .find(|function| function.id == kernel.function)
            .expect("function");
        let name = unit.interner.resolve(function.name.expect("source name"));
        assert_eq!(payload, if name == "empty" { 7 } else { 3 }, "{name}");
    }
}

fn run_virtual_u64(program: &radix_kir::Program, input: Option<u32>) -> u64 {
    run_virtual_cell(program, input, 8, 0).0
}

fn run_virtual_cell(program: &radix_kir::Program, input: Option<u32>, output_width: u32, initial: u64) -> (u64, u32) {
    use radix_kir::{ConstantValue, NamedExtents, Type, printer::BindingSource};
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    use std::collections::BTreeMap;

    let extents = NamedExtents::new();
    let output = if input.is_some() { "b1" } else { "b0" };
    let mut buffers = BTreeMap::from([
        (output.to_owned(), initial.to_le_bytes()[..output_width as usize].to_vec()),
        ("virtual_result_presence".to_owned(), u32::MAX.to_le_bytes().to_vec()),
    ]);
    let mut widths = BTreeMap::from([
        (output.to_owned(), output_width),
        ("virtual_result_presence".to_owned(), 4),
    ]);
    if let Some(input) = input {
        buffers.insert("b0".to_owned(), input.to_le_bytes().to_vec());
        widths.insert("b0".to_owned(), 4);
    }
    for scratch in &program.scratch {
        let Type::Scalar(ty) = scratch.elem else {
            panic!("scalar scratch")
        };
        let bytes = scratch.len.eval(&extents).expect("scratch extent") as usize * ty.size_bytes() as usize;
        widths.insert(scratch.name.clone(), ty.size_bytes());
        buffers.insert(scratch.name.clone(), vec![0; bytes.max(4)]);
    }
    for stage in 0..program.stages.len() {
        let compiled = compile_lane_stage(program, &radix_kir::Target::cranelift(), stage).expect("CPU KIR stage");
        let snapshots = buffers.clone();
        let mut inline: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::Constants(block) => block
                    .pack(|value| match value {
                        ConstantValue::Window(_) => {
                            Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                        }
                        ConstantValue::Extent { buffer, axis } if input.is_some() && buffer == "b0" && *axis == 0 => {
                            Ok(1u32.to_le_bytes().to_vec())
                        }
                        other => panic!("unexpected constant {other:?}"),
                    })
                    .expect("constants"),
                BindingSource::FaultRecord => vec![0; 32],
                _ => Vec::new(),
            })
            .collect();
        let mut args = Vec::new();
        for (i, binding) in compiled.stage.bindings.iter().enumerate() {
            let name = match &binding.source {
                BindingSource::Param(param) => Some(param.name()),
                BindingSource::Scratch(name) => Some(name.as_str()),
                _ => None,
            };
            if let Some(name) = name {
                let read = snapshots
                    .get(name)
                    .unwrap_or_else(|| panic!("missing buffer {name}"));
                let write = buffers.get_mut(name).expect("writable buffer");
                args.push(PackedArgRepr {
                    read: read.as_ptr(),
                    scratch: write.as_mut_ptr(),
                    len: write.len(),
                    element: widths[name],
                });
            } else {
                let bytes = &mut inline[i];
                args.push(PackedArgRepr {
                    read: bytes.as_mut_ptr(),
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 4,
                });
            }
        }
        let (workgroup, grid) = compiled.stage.launch.eval(&extents).expect("launch");
        let mut status = [0; 4];
        // SAFETY: all argument buffers remain alive and sized for the stage during the call.
        unsafe { (compiled.entry())(0, workgroup[0] * grid[0], args.as_ptr(), args.len(), status.as_mut_ptr()) };
        assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK, "stage {stage}: {status:?}");
        for (binding, bytes) in compiled.stage.bindings.iter().zip(&inline) {
            if matches!(binding.source, BindingSource::FaultRecord) {
                assert_eq!(u32::from_le_bytes(bytes[..4].try_into().unwrap()), 0, "stage {stage} fault");
            }
        }
    }
    let mut value = [0u8; 8];
    value[..output_width as usize].copy_from_slice(&buffers[output]);
    (
        u64::from_le_bytes(value),
        u32::from_le_bytes(buffers["virtual_result_presence"][..4].try_into().unwrap()),
    )
}

pub(in crate::lower) fn find_mir_function<'a>(
    unit: &'a crate::lower::LoweredMirUnit<'_>,
    name: &str,
) -> &'a crate::lower::MirFunction {
    unit.validated
        .program()
        .functions
        .iter()
        .find(|func| {
            func.name
                .is_some_and(|sym| unit.interner.resolve(sym) == name)
        })
        .unwrap_or_else(|| panic!("MIR function `{name}` not found"))
}

pub(super) fn count_panic_traps(func: &crate::lower::MirFunction) -> usize {
    func.blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Panic
            )
        })
        .count()
}

#[test]
fn point_method_projects_axes_for_literal_and_runtime_receivers() {
    let lowered = lower_source_to_mir(
        r#"
space Patch<size Side> {
    axis size edge ∈ [4, 8]
    axis size channels ∈ [1, 4]
    fn samples() → size ∴ edge * edge * channels
    fn edge_only() → size ∴ edge * edge
    fn limit() → size ∴ Side
    fn double_edge() → size ∴ edge_only() * 2
}
space P8 = Patch<size 8>
space Modes { axis size mode ∈ [1, 2] fn tag() → size ∴ mode * 2 }
space Product = P8 × Modes
fn read(point<Patch<size 8>> p) → unsigned { return p.samples() }
fn projection(point<Patch<size 8>> p) → unsigned { return p.edge_only() }
fn extent<size Q>(tensor<f32, [size Q]> t) → unsigned { return Q }
fn produce() → point<Patch<size 8>> { return point<Patch<size 8>> { edge ← 4, channels ← 1 } }
fn demo() {
    let _ a ← point<Patch<size 8>> { edge ← 4, channels ← 1 }
    let _ b ← point<Patch<size 8>> { edge ← 8, channels ← 4 }
    let _ c ← point<Patch<size 8>> { edge ← 8, channels ← 1 }
    assert a.samples() ≡ 16
    assert read(b) ≡ 256
    assert b.edge_only() ≡ c.edge_only()
    assert b.limit() ≡ 8
    assert produce().double_edge() ≡ 32
    let _ derived ← point<P8> { edge ← 4, channels ← 1 }
    assert derived.limit() ≡ 8
    let _ product ← point<Product> { edge ← 4, channels ← 1, mode ← 2 }
    assert product.limit() ≡ 8
    assert product.samples() ≡ 16
    assert product.tag() ≡ 4
}
fn extent_demo(point<Patch<size 8>> a) {
    let size Length ← a.samples()
    let list<f32> flat ← [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    do {
        let tensor<f32, [size Length]> data ← flat ↦ tensor<f32, [size Length]>
        assert extent(data) ≡ 16
    } catch err { assert false }
}
"#,
    );
    let demo = find_mir_function(&lowered, "demo");
    let produce = find_mir_function(&lowered, "produce");
    let produce_calls = demo
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|stmt| match &stmt.kind {
            MirStatementKind::Call { callee: MirCallee::Definition { source, .. }, .. } => {
                Some(*source) == produce.source
            }
            MirStatementKind::Call { callee: MirCallee::Function(id), .. } => *id == produce.id,
            _ => false,
        })
        .count();
    assert_eq!(produce_calls, 1, "method receiver must be evaluated once");
    let projection = find_mir_function(&lowered, "projection");
    let fields: Vec<_> = projection
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|stmt| {
            let MirStatementKind::Assign { value, .. } = &stmt.kind else {
                return None;
            };
            let MirValueKind::Operand(MirOperand::Place(place)) = &value.kind else {
                return None;
            };
            let [MirProjection::Field(field)] = place.projections.as_slice() else {
                return None;
            };
            Some(lowered.interner.resolve(*field))
        })
        .collect();
    assert_eq!(fields, ["edge"]);
    assert!(
        projection
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .all(|stmt| !matches!(stmt.kind, MirStatementKind::Construct { .. } | MirStatementKind::Call { .. }))
    );
    let extent = find_mir_function(&lowered, "extent_demo");
    assert!(
        extent
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|stmt| matches!(stmt.kind, MirStatementKind::Call { .. }))
    );
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn mixed_point_construction_declines_before_field_reads() {
    for field in ["wide", "narrow"] {
        let source = [
            r#"
space Mixed {
    axis u128 wide ∈ [1, 2]
    axis u32 narrow ∈ [3, 4]
}
"#,
            &format!("fn demo() {{ let _ p ← point<Mixed> {{ wide ← 1, narrow ← 3 }} let _ value ← p.{field} }}"),
        ]
        .concat();
        let lowered = lower_source_to_mir(&source);
        let symbols = crate::clif_jit_test::clif_jit_symbols();
        let function = find_mir_function(&lowered, "demo");
        let result =
            radix_mir_clif::emit_jit_function(&lowered.validated, &lowered.interner, &symbols, None, function.id);
        match result {
            Err(error) => assert!(format!("{error:?}").contains("point_wide_axis"), "{field}: {error:?}"),
            Ok(_) => panic!("{field} must decline a point with a wide axis"),
        }
    }
}

#[test]
fn point_construct_lowers_to_coordinate_only_aggregate_and_executes_via_clif_jit() {
    let lowered = lower_source_to_mir(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 2, 4]
    fn volume() → size ∴ edge * edge * (channels ↦ size)
}

fn make_swapped() → point<Patch<size 8>> {
    return point<Patch<size 8>> { channels ← 2, edge ← 4 }
}

fn read_coords(point<Patch<size 8>> p) → unsigned {
    return p.edge * 10 + (p.channels ↦ unsigned)
}

fn demo() {
    let point<Patch<size 8>> p ← make_swapped()
    let point<Patch<size 8>> q ← point<Patch<size 8>> { edge ← 8 } from p
    assert read_coords(p) ≡ 42
    assert q.edge ≡ 8
    assert q.channels ≡ 2
}
"#,
    );

    let make_swapped = find_mir_function(&lowered, "make_swapped");
    assert_eq!(
        count_panic_traps(make_swapped),
        0,
        "constant valid point should emit zero runtime panic traps"
    );

    // Verify aggregate stores ONLY ordered coordinates [edge, channels] (no methods/closures).
    let constructs: Vec<_> = make_swapped
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter_map(|stmt| match &stmt.kind {
            MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Point => {
                Some(aggregate)
            }
            _ => None,
        })
        .collect();
    assert_eq!(constructs.len(), 1);
    let MirAggregateFields::Ordered(items) = &constructs[0].fields else {
        panic!("expected ordered coordinate fields for MirAggregateKind::Point");
    };
    assert_eq!(
        items.len(),
        2,
        "point aggregate must hold ONLY the 2 coordinates (edge, channels), got: {items:?}"
    );

    // Verify authored axis order (`edge` first, `channels` second) despite reversed literal order.
    let mut const_values = Vec::new();
    for item in items {
        let MirAggregateItem::Operand(MirOperand::Place(place)) = item else {
            panic!("expected coordinate place operand, got {item:?}");
        };
        let assign_val = make_swapped
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .find_map(|stmt| match &stmt.kind {
                MirStatementKind::Assign { place: assign_place, value } if assign_place == place => Some(&value.kind),
                _ => None,
            })
            .expect("coordinate local assignment");
        match assign_val {
            MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(v))) => {
                const_values.push(*v);
            }
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(v))) => {
                const_values.push(*v as u64);
            }
            other => panic!("expected constant coordinate assignment, got {other:?}"),
        }
    }
    assert_eq!(const_values, vec![4, 2]);

    // Verify read_coords reads directly via MirProjection::Field.
    let read_coords = find_mir_function(&lowered, "read_coords");
    let has_field_proj = read_coords
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .any(|stmt| format!("{stmt:?}").contains("Field("));
    assert!(has_field_proj, "expected MirProjection::Field coordinate reads");

    // Verify end-to-end execution on Cranelift JIT!
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn space_relations_membership_and_widening_execute() {
    let lowered = lower_source_to_mir(
        r#"
space Grid { axis size x ∈ [1, 2, 3, 4] }
space A = Grid { with x ≼ 2 }
space Tiny = A { with x ≡ 1 }
space B = Grid { with x ≻ 2 }
space ACopy = Grid { with x ≼ 2 }
fn parent(point<Grid> p) → unsigned ∴ p.x
fn member(point<Grid> p) → bool ∴ p ∈ A
fn not_member(point<Grid> p) → bool ∴ p ∉ A
fn demo() {
    let _ one ← point<Grid> { x ← 1 }
    let _ three ← point<Grid> { x ← 3 }
    let _ tiny ← point<Tiny> { x ← 1 }
    assert member(one)
    assert ¬member(three)
    assert not_member(three)
    assert ¬not_member(one)
    assert parent(tiny) ≡ 1
    assert A ⊂ Grid
    assert A ⊆ Grid
    assert Grid ⊃ A
    assert Grid ⊇ A
    assert ¬(A ⊃ Grid)
    assert ¬(Grid ⊆ A)
    assert A ≡ ACopy
    assert A ⊆ ACopy
    assert A ⊇ ACopy
    assert ¬(A ⊂ ACopy)
    assert ¬(A ⊃ ACopy)
    assert A ≢ B
    assert ¬(A ≡ B)
    assert ¬(A ⊆ B)
    assert ¬(B ⊆ A)
}
"#,
    );
    let member = find_mir_function(&lowered, "member");
    let mir = format!("{member:#?}");
    assert!(mir.contains("Field(") && mir.contains("LtEq"), "{mir}");
    assert!(!mir.contains("Collection("), "membership must read coordinates directly: {mir}");
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn space_projection_reuses_prefix_dependencies() {
    let source = r#"
space Image {
    axis u16 width ∈ [1, 2, 255, 512, 65535]
    axis u16 height ∈ [1, 2, 3]
    axis u16 display ∈ [0, 1, 2, 3]
    fn geometry() → size ∴ width * height
    fn varying() → size ∴ width * height + display
}
space Safe {
    axis u16 width ∈ [0, 1, 2]
    axis u16 display ∈ [0, 1, 2, 3]
    without width ≡ 0
    fn quotient() → size ∴ 10 / width
}
space Filtered {
    axis u16 width ∈ [0, 1, 2]
    axis u16 display ∈ [0, 1, 2, 3]
    fn quotient() → size ∴ 10 / width
}
fn seed() → signed ∴ 0
fn demo() {
    mut signed geometry_count ← seed()
    mut signed varying_count ← seed()
    assert (∀ from Image let p ∴ p.geometry() ≡ p.width * p.height)
    assert geometry_count ≡ 15
    assert (∀ from Image let p ∴ p.varying() ≡ p.width * p.height + p.display)
    assert varying_count ≡ 60
    assert (∀ from Safe let p ∴ p.quotient() ≻ 0)
    assert (∀ from Filtered let p if p.width ≢ 0 ∴ p.quotient() ≻ 0)
}
main { demo() }
"#;
    let baseline = source
        .replace("from Image let p", "from Image mut p")
        .replace("geometry_count ≡ 15", "geometry_count ≡ 60");
    let higher_cost = |text: &str| {
        text.replace(
            "axis u16 width ∈ [1, 2, 255, 512, 65535]",
            "axis u8 width ∈ [1, 2, 31, 63, 255]",
        )
        .replace("axis u16 height ∈ [1, 2, 3]", "axis u8 height ∈ [1, 2, 3]")
        .replace(
            "fn geometry() → size ∴ width * height",
            "fn geometry() → size ∴ width * height + 1000000 / (width + height)",
        )
        .replace(
            "p.geometry() ≡ p.width * p.height",
            "p.geometry() ≡ p.width * p.height + 1000000 / (p.width + p.height)",
        )
    };
    let complex = higher_cost(source);
    let complex_baseline = higher_cost(&baseline);
    let object_sizes = |unit: &crate::lower::LoweredMirUnit<'_>| {
        use object::{Object, ObjectSection};
        let artifact = radix_mir_clif::emit_object(&unit.validated, &unit.interner).unwrap();
        let parsed = object::File::parse(artifact.bytes.as_slice()).unwrap();
        let text: u64 = parsed
            .sections()
            .filter(|section| section.kind() == object::SectionKind::Text)
            .map(|section| section.size())
            .sum();
        (text, artifact.bytes.len())
    };
    let clean = |text: &str| {
        text.replace("assert geometry_count ≡ 15", "pass")
            .replace("assert geometry_count ≡ 60", "pass")
            .replace("assert varying_count ≡ 60", "pass")
            .replace(
                "p.geometry() ≡ p.width * p.height + 1000000 / (p.width + p.height)",
                "p.geometry() ≻ 0",
            )
            .replace("p.geometry() ≡ p.width * p.height", "p.geometry() ≻ 0")
    };
    for (label, optimized_source, baseline_source) in [
        ("simple", source, baseline.as_str()),
        ("higher-cost", complex.as_str(), complex_baseline.as_str()),
    ] {
        let optimized = lower_source_to_mir(optimized_source);
        let unoptimized = lower_source_to_mir(baseline_source);
        assert_eq!(
            find_mir_function(&optimized, "demo").locals.len(),
            find_mir_function(&unoptimized, "demo").locals.len() + 2,
            "one cache uses an exclusive group end and value"
        );
        for (unit, text, expected_geometry) in [(&optimized, optimized_source, 15), (&unoptimized, baseline_source, 60)]
        {
            let demo = find_mir_function(unit, "demo");
            let instrumented = instrument_projection_counts(unit, demo.id, text);
            let stdout = crate::clif_jit_test::run_clif_jit_function(&instrumented, &unit.interner, demo.id);
            assert!(stdout.is_empty());
            eprintln!("{label} measured projection evaluations: geometry={expected_geometry}, varying=60");
        }
        eprintln!(
            "{label} text/object bytes: optimized={:?}, baseline={:?}; cache: 1 signed + 1 unsigned local",
            object_sizes(&optimized),
            object_sizes(&unoptimized)
        );
        if std::env::var_os("FABER_BENCH_SPACE_REUSE").is_none() {
            continue;
        }
        let fast = lower_source_to_mir(&clean(optimized_source));
        let slow = lower_source_to_mir(&clean(baseline_source));
        let compile = |unit: &crate::lower::LoweredMirUnit<'_>| {
            let demo = find_mir_function(unit, "demo");
            let symbols = crate::clif_jit_test::clif_jit_symbols();
            radix_mir_clif::emit_jit_function(&unit.validated, &unit.interner, &symbols, None, demo.id).unwrap()
        };
        let fast_image = compile(&fast);
        let slow_image = compile(&slow);
        let measure = |image: &radix_mir_clif::JitProgram, iterations: u32| {
            let mut host = crate::clif_jit_test::ClifJitHost::default();
            let entry = image.incipit();
            let start = std::time::Instant::now();
            for _ in 0..iterations {
                // SAFETY: the JIT image and its live host remain owned for every invocation.
                assert_eq!(unsafe { entry((&raw mut host).cast()) }, 0);
            }
            start.elapsed().as_nanos() / u128::from(iterations)
        };
        let _ = measure(&fast_image, 10);
        let _ = measure(&slow_image, 10);
        let mut fast_samples = Vec::new();
        let mut slow_samples = Vec::new();
        for round in 0..12 {
            if round % 2 == 0 {
                fast_samples.push(measure(&fast_image, 100));
                slow_samples.push(measure(&slow_image, 100));
            } else {
                slow_samples.push(measure(&slow_image, 100));
                fast_samples.push(measure(&fast_image, 100));
            }
        }
        fast_samples.sort_unstable();
        slow_samples.sort_unstable();
        eprintln!(
            "{label} end-to-end ns/run, 12 interleaved 100-run samples: optimized median={}, range={}-{}; baseline median={}, range={}-{}",
            fast_samples[6], fast_samples[0], fast_samples[11], slow_samples[6], slow_samples[0], slow_samples[11]
        );
    }
}

#[test]
fn space_projection_skips_trivial_filtered_and_nonrepeating_cases() {
    let source = r#"
space Image {
    axis u16 width ∈ [1, 2, 3]
    axis u16 height ∈ [1, 2]
    axis u16 display ∈ [0, 1, 2, 3]
    fn axis() → size ∴ width
    fn cheap() → size ∴ width + height
    fn trivial_mul() → size ∴ width * 1
    fn constant_factor() → size ∴ width * 3
    fn constant_work() → size ∴ width + 2 * 3
    fn geometry() → size ∴ width * height
}
space Unique = Image { with display ≡ 0 }
space Mixed = Image { with width ≢ 1 or display ≡ 0 }
fn demo() {
    assert (∀ from Image let p ∴ p.axis() ≡ p.width)
    assert (∀ from Image let p ∴ p.cheap() ≡ p.width + p.height)
    assert (∀ from Image let p ∴ p.trivial_mul() ≡ p.width)
    assert (∀ from Image let p ∴ p.constant_factor() ≡ p.width * 3)
    assert (∀ from Image let p ∴ p.constant_work() ≡ p.width + 6)
    assert (∀ from Unique let p ∴ p.geometry() ≡ p.width * p.height)
    assert (∀ from Mixed let p ∴ p.geometry() ≡ p.width * p.height)
    assert (∀ from Image let p if p.display ≡ 0 ∴ p.geometry() ≡ p.width * p.height)
    assert (∀ from Image let p ∴ when p.display ≡ 0 then p.geometry() ≡ p.width * p.height else true)
}
"#;
    let optimized = lower_source_to_mir(source);
    let baseline = lower_source_to_mir(&source.replace("let p", "mut p"));
    let demo = find_mir_function(&optimized, "demo");
    let other = find_mir_function(&baseline, "demo");
    assert_eq!(demo.locals.len(), other.locals.len(), "no candidate should allocate a cache");
    assert_eq!(demo.blocks.len(), other.blocks.len(), "no candidate should add cache branches");
    assert!(crate::clif_jit_test::run_clif_jit_function(&optimized.validated, &optimized.interner, demo.id).is_empty());
}

/// Count actual executions immediately before each inlined method multiplication.
fn instrument_projection_counts<'a>(
    unit: &'a crate::lower::LoweredMirUnit<'a>,
    demo: radix_mir::MirFunctionId,
    source: &str,
) -> radix_mir::ValidatedMir<'a> {
    let offsets: Vec<_> = source
        .match_indices("width * height")
        .take(2)
        .map(|(offset, _)| offset as u32)
        .collect();
    assert_eq!(offsets.len(), 2);
    let mut program = unit.validated.program().clone();
    let function = program
        .functions
        .iter_mut()
        .find(|function| function.id == demo)
        .unwrap();
    let counter = |name: &str| {
        function
            .locals
            .iter()
            .find(|local| {
                local
                    .name
                    .is_some_and(|name_id| unit.interner.resolve(name_id) == name)
            })
            .map(|local| (local.id, local.ty))
            .unwrap()
    };
    let counters = [counter("geometry_count"), counter("varying_count")];
    let mut next_id = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Assign { value, .. } => Some(value.id.0),
            _ => None,
        })
        .max()
        .unwrap_or(0)
        + 1;
    let mut inserted = [0, 0];
    for block in &mut function.blocks {
        let mut statements = Vec::new();
        for statement in std::mem::take(&mut block.statements) {
            if let MirStatementKind::Assign { value, .. } = &statement.kind
                && matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })
                && let Some(index) = offsets
                    .iter()
                    .position(|offset| *offset == value.span.start)
            {
                let (local, ty) = counters[index];
                statements.push(MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(local),
                        value: radix_mir::MirValue {
                            id: radix_mir::MirValueId(next_id),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(local)),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty,
                            span: statement.span,
                        },
                    },
                    span: statement.span,
                });
                next_id += 1;
                inserted[index] += 1;
            }
            statements.push(statement);
        }
        block.statements = statements;
    }
    assert_eq!(inserted, [1, 1], "instrument the unique inlined operation at each method site");
    radix_mir::ValidatedMir::new(program, unit.validated.validation().clone()).expect("instrumented MIR validates")
}

#[test]
fn runtime_point_construct_lowers_membership_checks_and_trap_cfg() {
    let lowered = lower_source_to_mir(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 2, 4]
    with edge ≢ 0 and Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 2
}

space EvenGrid {
    axis i32 x ∈ 0 ‥ 10 step 2
    axis i32 y ∈ [1, 2, 4]
}

fn build_runtime(unsigned e, u32 c) → point<Patch<size 8>> {
    return point<Patch<size 8>> { edge ← e, channels ← c }
}

fn build_step_range(i32 x, i32 y) → point<EvenGrid> {
    return point<EvenGrid> { x ← x, y ← y }
}

fn build_spread_and_refine(point<Patch<size 8>> p, unsigned next_edge) → unsigned {
    let _ c ← point<Patch<size 8> { with edge ≢ 2 }> { edge ← next_edge } from p
    return c.edge * 10 + (c.channels ↦ unsigned)
}

fn demo() {
    let unsigned e0 ← 4
    let u32 c0 ← 1
    let unsigned e1 ← 8
    let point<Patch<size 8>> a ← build_runtime(e0, c0)
    let point<EvenGrid> b ← build_step_range(6, 4)
    let unsigned refined ← build_spread_and_refine(a, e1)
    assert a.edge ≡ 4
    assert a.channels ≡ 1
    assert b.x ≡ 6
    assert b.y ≡ 4
    assert refined ≡ 81
}
"#,
    );

    let build_runtime = find_mir_function(&lowered, "build_runtime");
    assert!(
        count_panic_traps(build_runtime) >= 1,
        "runtime point coordinates must lower membership check + Panic trap"
    );
    assert!(
        build_runtime
            .blocks
            .iter()
            .any(|b| matches!(b.terminator.kind, MirTerminatorKind::Unreachable)),
        "trap block must terminate with Unreachable"
    );

    let build_step_range = find_mir_function(&lowered, "build_step_range");
    assert!(
        count_panic_traps(build_step_range) >= 1,
        "runtime stepped IntRange coordinates must lower membership check + Panic trap"
    );

    let build_spread_and_refine = find_mir_function(&lowered, "build_spread_and_refine");
    assert!(
        count_panic_traps(build_spread_and_refine) >= 1,
        "spread + inline refine point construction must lower membership check + Panic trap"
    );

    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn unsigned_u32_step_and_predicate_div_mod_execute_without_signed_widening() {
    let lowered = lower_source_to_mir(
        r#"
space UnsignedGrid<size Side> {
    axis u32 ch ∈ 2 ‥ 10 step 2
    axis size edge ∈ 2 ‥ 10 step 2
    with ch % 2 ≡ 0 and ch / 2 ≽ 1
    with edge % 2 ≡ 0 and Side / edge ≽ 1
    with ch ∈ 2 ‥ 10 step 2
}

space TrueDivGrid {
    axis u32 ch ∈ [2, 4, 6]
    axis size edge ∈ [2, 4, 6]
    with ch ÷ 2 ≽ 1.0 and edge ÷ 2 ≽ 1.0
}

fn make_unsigned(u32 ch, unsigned edge) → point<UnsignedGrid<size 8>> {
    return point<UnsignedGrid<size 8>> { ch ← ch, edge ← edge }
}

fn make_truediv(u32 ch, unsigned edge) → point<TrueDivGrid> {
    return point<TrueDivGrid> { ch ← ch, edge ← edge }
}

fn demo() {
    let u32 c0 ← 4
    let unsigned e0 ← 8
    let unsigned e1 ← 6
    let _ u ← make_unsigned(c0, e0)
    let _ t ← make_truediv(c0, e1)
    assert u.ch ≡ 4
    assert u.edge ≡ 8
    assert t.ch ≡ 4
    assert t.edge ≡ 6
}
"#,
    );

    let make_unsigned = find_mir_function(&lowered, "make_unsigned");
    assert!(
        count_panic_traps(make_unsigned) >= 1,
        "runtime u32/size coordinates must lower membership check + Panic trap"
    );
    let convert_count = make_unsigned
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .filter(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::Convert(_))
            )
        })
        .count();
    assert_eq!(
        convert_count, 0,
        "u32 and size step/mod/div checks should not emit Convert widening"
    );

    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn derived_and_type_level_space_refinements_preserve_runtime_checks() {
    let lowered = lower_source_to_mir(
        r#"
space BasePatch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 2, 4]
    with Side % edge ≡ 0
}

space EvenNoTwo = BasePatch<size 8> { with edge ≢ 2 }

fn make_derived(unsigned e, u32 c) → point<EvenNoTwo> {
    return point<EvenNoTwo> { edge ← e, channels ← c }
}

fn read_inline(unsigned e, u32 c) → unsigned {
    let _ p ← point<BasePatch<size 8> { with edge ≢ 2 }> { edge ← e, channels ← c }
    return p.edge
}

fn demo() {
    let unsigned e0 ← 4
    let u32 c0 ← 2
    let _ d ← make_derived(e0, c0)
    let unsigned r ← read_inline(e0, c0)
    assert d.edge ≡ 4
    assert r ≡ 4
}
"#,
    );

    let make_derived = find_mir_function(&lowered, "make_derived");
    assert!(
        count_panic_traps(make_derived) >= 1,
        "derived refined space must lower membership trap"
    );

    let read_inline = find_mir_function(&lowered, "read_inline");
    assert!(
        count_panic_traps(read_inline) >= 1,
        "inline refined space must lower membership trap"
    );
    // Verify SpaceRef::Refine on the constructed Point aggregate retains its predicate in TypeTable!
    let construct_ty = read_inline
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .find_map(|stmt| match &stmt.kind {
            MirStatementKind::Construct { destination, aggregate } if aggregate.kind == MirAggregateKind::Point => {
                match destination.base {
                    radix_mir::MirPlaceBase::Temp(temp_id) => read_inline
                        .temps
                        .iter()
                        .find(|t| t.id == temp_id)
                        .map(|t| t.ty),
                    radix_mir::MirPlaceBase::Local(local_id) => read_inline
                        .locals
                        .iter()
                        .find(|l| l.id == local_id)
                        .map(|l| l.ty),
                }
            }
            _ => None,
        })
        .expect("MirAggregateKind::Point construct");
    let types = lowered.validated.validation().types.as_table();
    let Type::Point(ref space_ref) = *types.get(construct_ty.semantic_id()) else {
        panic!("expected Type::Point construct type");
    };
    let domain = types
        .resolve_space_ref_domain_readonly(space_ref)
        .expect("domain specialization")
        .expect("domain present");
    assert!(
        !matches!(
            domain.predicate,
            radix_types::SpacePredicateExpr::Value(SpaceAxisValue::Bool(true))
        ),
        "resolve_space_ref_domain_readonly must conjoin SpaceRef::Refine predicate: {:?}",
        domain.predicate
    );
    let edge_val = SpaceAxisValue::Int(2);
    let ch_val = SpaceAxisValue::Int(1);
    assert_eq!(
        domain
            .predicate
            .eval_partial(&[Some(edge_val), Some(ch_val)], Some(types)),
        Some(false),
        "resolved SpaceRef::Refine domain must reject edge=2"
    );

    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn space_loop_visits_members_and_executes_clif() {
    let lowered = lower_source_to_mir(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
}

space Patches = Patch<size 16>
space Empty {
    axis size x ∈ 0 ‥ 0
}
space Stride {
    axis signed x ∈ -2 ‥ 5 step 2
}
space Upper {
    axis size x ∈ 9223372036854775808 ‥ 9223372036854775812 step 2
}

fn write_tensor(mut tensor<unsigned, [3, 3]> out) {
    for from Patches at [i, j] let [edge, channels] {
        out[[i, j]] ← edge * edge * channels
    }
}

fn demo() {
    mut unsigned c0 ← 99
    mut unsigned c1 ← 99
    mut unsigned c2 ← 99
    mut unsigned c3 ← 99
    mut unsigned c4 ← 99
    mut unsigned c5 ← 99
    mut unsigned c6 ← 99
    mut unsigned c7 ← 99
    mut unsigned c8 ← 99
    mut unsigned count ← 0
    for from Patches at [i, j] let [edge, channels] {
        count ← count + 1
        if edge ≡ 4 and channels ≡ 3 { assert false }
        let signed index ← i * 3 + j
        let unsigned value ← edge * edge * channels
        if index ≡ 0 { c0 ← value }
        if index ≡ 1 { c1 ← value }
        if index ≡ 2 { c2 ← value }
        if index ≡ 3 { c3 ← value }
        if index ≡ 4 { c4 ← value }
        if index ≡ 5 { c5 ← value }
        if index ≡ 6 { c6 ← value }
        if index ≡ 7 { c7 ← value }
        if index ≡ 8 { c8 ← value }
    }
    assert count ≡ 8
    assert c0 ≡ 4
    assert c1 ≡ 12
    assert c2 ≡ 16
    assert c3 ≡ 16
    assert c4 ≡ 99
    assert c5 ≡ 64
    assert c6 ≡ 64
    assert c7 ≡ 192
    assert c8 ≡ 256
    mut unsigned sum ← 0
    for from Patches let p {
        sum ← sum + p.edge * p.edge * p.channels
    }
    assert sum ≡ 624
    mut unsigned reference ← 0
    for exclusive 3 let i {
        mut unsigned edge ← 2
        if i ≡ 1 { edge ← 4 }
        if i ≡ 2 { edge ← 8 }
        for exclusive 3 let j {
            mut unsigned channels ← 1
            if j ≡ 1 { channels ← 3 }
            if j ≡ 2 { channels ← 4 }
            if edge ≢ 4 or channels ≢ 3 {
                reference ← reference + edge * edge * channels
            }
        }
    }
    assert sum ≡ reference
    mut unsigned selected ← 0
    for from Patches let p {
        if p.edge ≡ 2 { continue }
        if p.edge ≡ 8 { break }
        selected ← selected + 1
    }
    assert selected ≡ 2
    mut unsigned early_count ← 0
    for from Patches at [i, j] let p {
        if i ≡ 0 and j ≡ 1 { break }
        early_count ← early_count + 1
    }
    assert early_count ≡ 1
    mut unsigned outer_count ← 0
    mut unsigned inner_count ← 0
    for exclusive 2 let outer {
        for from Patches at [i, j] let p {
            if i ≡ 0 and j ≡ 1 { break }
            inner_count ← inner_count + 1
        }
        outer_count ← outer_count + 1
    }
    assert outer_count ≡ 2
    assert inner_count ≡ 2
    for from Empty let p { assert false }
    mut signed stride_sum ← 0
    for from Stride let p { stride_sum ← stride_sum + p.x }
    assert stride_sum ≡ 4
    mut unsigned upper_count ← 0
    for from Upper let p {
        if p.x ≡ 9223372036854775808 { upper_count ← upper_count + 1 }
        if p.x ≡ 9223372036854775810 { upper_count ← upper_count + 1 }
    }
    assert upper_count ≡ 2
}
"#,
    );
    let tensor = find_mir_function(&lowered, "write_tensor");
    assert!(format!("{tensor:?}").contains("TensorSet"));
    assert_eq!(
        count_point_constructs(tensor),
        0,
        "destructured host space loop must not construct a Point"
    );
    if std::env::var_os("FABER_DUMP_SPACE_LOOP_MIR").is_some() {
        eprintln!("{}", radix_mir::dump_program(lowered.validated.program()));
    }
    let demo = find_mir_function(&lowered, "demo");
    assert!(!demo.blocks.iter().flat_map(|block| &block.statements).any(|stmt| {
        matches!(&stmt.kind, MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Array)
    }), "space traversal must not construct a product array");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn space_introspection_and_compact_lookup_execute() {
    let lowered = lower_source_to_mir(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
}
space Patches = Patch<size 16>
space Rect {
    axis size x ∈ [3, 7, 9]
    axis size y ∈ [2, 6]
}
space EmptyLookup {
    axis size x ∈ 0 ‥ 0
}
space Grid { axis signed x ∈ [10, 3, -5, 8] }
space Left = Grid { with x ≡ 10 }
space Right = Grid { with x ≡ -5 }
space Chain = Grid ∖ Left ∖ Right
space Large {
    axis size x ∈ 0 ‥ 257
    axis size y ∈ 0 ‥ 257
    without x ≡ 0
}
space Steps { axis signed x ∈ -2 ‥ 5 step 2 }
space High { axis size x ∈ 9223372036854775808 ‥ 9223372036854775812 step 2 }
space Flags { axis bool enabled ∈ [true, false] }
space Narrow { axis u32 value ∈ [2, 4] }
space Tags { axis string tag ∈ ["a", "b"] }
enum Mode { Fast, Exact }
space Modes { axis Mode mode ∈ [Mode.Fast, Mode.Exact] }
fn empty_lookup(signed i) → point<EmptyLookup> {
    return EmptyLookup[i]
}
fn empty_ordinal(point<EmptyLookup> p) → signed { return EmptyLookup.ordinal(p) }
fn empty_indices(point<EmptyLookup> p) → list<signed, [1]> { return EmptyLookup.indices(p) }
fn checked_lookup(signed i) → point<Patches> {
    return Patches[i]
}
fn large_count() → signed { return Large.length() }
fn mode_ordinal(point<Modes> p) → signed { return Modes.ordinal(p) }
fn demo() {
    assert Patches.rank() ≡ 2
    assert Patches.shape()[0] ≡ 3
    assert Patches.shape()[1] ≡ 3
    assert Patches.capacity() ≡ 9
    assert Patches.length() ≡ 8
    mut signed ordinal ← 0
    for from Patches let p {
        let _ q ← Patches[ordinal]
        assert p.edge ≡ q.edge
        assert p.channels ≡ q.channels
        assert Patches.ordinal(q) ≡ ordinal
        ordinal ← ordinal + 1
    }
    let _ after ← Patches[4]
    assert after.edge ≡ 4
    assert after.channels ≡ 4
    assert Patches.ordinal(after) ≡ 4
    assert Patches.indices(after)[0] ≡ 1
    assert Patches.indices(after)[1] ≡ 2
    let _ rectangle ← Rect[4]
    assert rectangle.x ≡ 9
    assert rectangle.y ≡ 2
    assert Rect.ordinal(rectangle) ≡ 4
    assert Rect.indices(rectangle)[0] ≡ 2
    assert Rect.indices(rectangle)[1] ≡ 0
    assert Chain.length() ≡ 2
    assert Chain[0].x ≡ 3
    assert Chain[1].x ≡ 8
    let _ chain ← Chain[1]
    assert Chain.ordinal(chain) ≡ 1
    assert Chain.indices(chain)[0] ≡ 3
    assert Grid.ordinal(chain) ≡ 3
    assert Grid.indices(chain)[0] ≡ 3
    assert large_count() ≡ 65792
    let _ step ← Steps[2]
    assert step.x ≡ 2
    assert Steps.ordinal(step) ≡ 2
    assert Steps.indices(step)[0] ≡ 2
    let _ high ← High[1]
    assert high.x ≡ 9223372036854775810
    assert High.ordinal(high) ≡ 1
    assert High.indices(high)[0] ≡ 1
    let _ flag ← Flags[1]
    assert Flags.ordinal(flag) ≡ 1
    assert Flags.indices(flag)[0] ≡ 1
    let _ narrow ← Narrow[1]
    assert Narrow.ordinal(narrow) ≡ 1
    assert Narrow.indices(narrow)[0] ≡ 1
    let _ tag ← Tags[1]
    assert Tags.ordinal(tag) ≡ 1
    assert Tags.indices(tag)[0] ≡ 1
    let _ mode ← Modes[1]
    assert mode_ordinal(mode) ≡ 1
    assert Modes.indices(mode)[0] ≡ 1
}
"#,
    );
    let demo = find_mir_function(&lowered, "demo");
    let empty = find_mir_function(&lowered, "empty_lookup");
    assert!(count_panic_traps(empty) > 0);
    assert!(count_panic_traps(find_mir_function(&lowered, "empty_ordinal")) > 0);
    assert!(count_panic_traps(find_mir_function(&lowered, "empty_indices")) > 0);
    assert!(!empty.blocks.iter().flat_map(|block| &block.statements).any(|statement| matches!(&statement.kind, MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Point)));
    let checked = find_mir_function(&lowered, "checked_lookup");
    let count = find_mir_function(&lowered, "large_count");
    assert!(!count.blocks.iter().flat_map(|block| &block.statements).any(|statement| matches!(&statement.kind, MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Array)), "cardinality counting must not materialize the product");
    let trap = checked.blocks.iter().find(|block| {
        matches!(block.terminator.kind, MirTerminatorKind::Unreachable)
            && block.statements.iter().any(|statement| matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Panic))
            && !block.statements.iter().any(|statement| matches!(&statement.kind, MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Point))
    }).expect("failed lookup traps without constructing a point");
    assert!(checked.blocks.iter().filter(|block| matches!(&block.terminator.kind, MirTerminatorKind::Branch { else_block, .. } if *else_block == trap.id)).count() >= 2, "negative and out-of-bounds paths must both reach the trap");
    if std::env::var_os("FABER_DUMP_SPACE_LOOKUP_MIR").is_some() {
        eprintln!("{}", radix_mir::dump_program(lowered.validated.program()));
    }
    assert!(crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id).is_empty());
}

#[test]
fn device_space_cardinality_and_lookup_fail_closed() {
    for (label, source, expected_issue, expected_message) in [
        (
            "cardinality",
            r#"
space Large {
    axis size x ∈ 0 ‥ 257
    axis size y ∈ 0 ‥ 257
    without x ≡ 0
}

@ kernel
@ public
fn large_count() → bool {
    return Large.length() ≡ 0
}
"#,
            "unsupported_mir_lowering_device_space_cardinality_scan_not_yet",
            "unsupported MIR lowering: device space cardinality scan",
        ),
        (
            "lookup",
            r#"
space Values {
    axis u32 x ∈ [1, 2, 3]
    without x ≡ 2
}
@ kernel
@ public
fn lookup_value(i32 i) → u32 {
    return Values[i].x
}
"#,
            "unsupported_mir_lowering_device_space_ordinal_lookup_not_yet",
            "unsupported MIR lowering: device space ordinal lookup",
        ),
    ] {
        let options = crate::lower::MirLoweringOptions {
            kernel_lowering: crate::lower::KernelLowering::Device,
            ..crate::lower::MirLoweringOptions::default()
        };
        let errors = try_lower_source_to_mir(source, options)
            .expect_err(&format!("{label}: device space lowering must fail closed"));
        assert!(
            errors
                .iter()
                .any(|error| error.issue == expected_issue && error.message == expected_message),
            "{label}: expected ({expected_issue}, {expected_message:?}), got {errors:?}"
        );
    }
}

#[test]
fn space_size_witnesses_lower_into_generic_tensor_work() {
    let lowered = lower_source_to_mir(
        r#"
space Sizes {
    axis size edge ∈ [0, 2, 4]
    fn samples() → size ∴ edge * edge
}

fn copy_plus_one<size N>(tensor<u32, [N]> src, mut tensor<u32, [N]> dst) {
    for exclusive N at [i] {
        dst[[i]] ← src[[i]] + 1
    }
}

fn run() {
    for from Sizes let p {
        let size Side ← p.edge
        let size Arithmetic ← p.edge * p.edge
        let unsigned typed ← p.samples()
        let size Typed ← typed
        let size Direct ← p.samples()
        let tensor<u32, [size Side]> side ← tu32[size Side] {}
        let tensor<u32, [size Arithmetic]> input ← tu32[size Arithmetic] {}
        mut tensor<u32, [size Typed]> typed_output ← tu32[size Typed] {}
        mut tensor<u32, [size Direct]> direct_output ← tu32[size Direct] {}
        copy_plus_one(input, mut typed_output)
        copy_plus_one(input, mut direct_output)
        assert side.length() ≡ p.edge
        assert typed_output.length() ≡ direct_output.length()
    }
}
"#,
    );
    let function = find_mir_function(&lowered, "run");
    assert!(
        function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|stmt| matches!(stmt.kind, MirStatementKind::Call { .. }))
    );
    assert!(
        function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|stmt| {
                matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. }
                if matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                    if conversion.store.is_some()))
            }),
        "unsigned constructor extents must retain a checked store"
    );
}

#[test]
fn space_size_witness_non_space_control() {
    let _ = analyze_source_for_lowering(
        r#"
fn control(signed n) {
    let size N ← n
    let tensor<f32, [size N]> scratch ← tf32[size N] {}
    assert scratch.length() ≡ N
}
"#,
    );
}

#[test]
fn space_size_witness_non_space_unsigned() {
    let _ = analyze_source_for_lowering(
        r#"
fn control(unsigned n, signed m) {
    let size N ← n
    let size M ← m
    let tensor<f32, [size N]> scratch ← tf32[size N] {}
    let tensor<f32, [size N, size M]> grid ← tf32[size N, size M] {}
    assert scratch.length() ≡ N
}
"#,
    );
}

#[test]
fn space_size_witness_non_space_u32() {
    let _ = analyze_source_for_lowering(
        r#"
fn control(signed n) {
    let size N ← n
    let tensor<u32, [size N]> scratch ← tu32[size N] {}
    assert scratch.length() ≡ N
}
"#,
    );
}

#[test]
fn space_size_witness_image_lowers_with_runtime_and_literal_sizes() {
    let case = include_str!("../../../../corpus/behavior/space-size-witness-image/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .expect("Faber section")
        .1
        .split_once("\n+++ text stdout")
        .expect("stdout section")
        .0;
    let lowered = lower_source_to_mir(source);
    let dump = radix_mir::dump_program(lowered.validated.program());
    let types = lowered.validated.validation().types.as_table();
    let shape_arguments = lowered
        .monomorphizations
        .iter()
        .flat_map(|instance| &instance.key.shape_args)
        .map(|id| types.get_index(*id))
        .collect::<Vec<_>>();
    assert!(
        shape_arguments
            .iter()
            .any(|shape| matches!(shape, IndexExpr::Literal(4)))
    );
    assert!(
        shape_arguments
            .iter()
            .any(|shape| matches!(shape, IndexExpr::Literal(16)))
    );
    assert!(
        shape_arguments
            .iter()
            .any(|shape| matches!(shape, IndexExpr::Runtime(_))),
        "the space loop must keep a runtime witness rather than specializing each axis value"
    );
    if std::env::var_os("FABER_DUMP_SIZE_WITNESS_MIR").is_some() {
        eprintln!("{dump}");
        for instance in &lowered.monomorphizations {
            eprintln!(
                "shape arguments: {:?}",
                instance
                    .key
                    .shape_args
                    .iter()
                    .map(|id| types.get_index(*id))
                    .collect::<Vec<_>>()
            );
        }
    }
    assert!(dump.contains("tensor_create"), "runtime-sized scratch tensors must reach MIR");
}

#[test]
fn composed_spaces_match_reference_on_host_routes() {
    let fixture = include_str!("../../../../corpus/behavior/space-composed-host/main.fab");
    let source = fixture.split_once("+++ faber\n").expect("fixture source").1;
    let (analysis, _) = analyze_source_for_lowering(source);
    for target in [
        Target::HirRust,
        Target::HirC,
        Target::HirGo,
        Target::HirPython,
        Target::HirSwift,
        Target::HirTypeScript,
    ] {
        let err = radix_codegen_shared::reject_space_loop(analysis.hir.as_ref().expect("HIR"), &analysis.types, target)
            .expect_err("source target must refuse spaces");
        assert!(
            err.args
                .iter()
                .any(|arg| { arg.name == "issue" && arg.value == "space_loop_target_unsupported_not_yet" })
        );
    }
    let lowered = lower_source_to_mir(source);
    radix_mir_clif::emit_object(&lowered.validated, &lowered.interner).expect("native CLIF object");
    let lir =
        radix_lir_lower::lower_program_with_config(&lowered.validated, radix_lir_lower::LowerConfig::native_host())
            .expect("LIR host lowering");
    let checked = radix_lir::validate(&lir).expect("LIR validation");
    let func = lir
        .functions
        .iter()
        .find(|f| f.name == "verify")
        .expect("verify function");
    let result = radix_lir_oracle::run(
        &checked,
        func.id,
        &[radix_lir::semantics::Scalar::Ptr(0)],
        &mut radix_lir_oracle::NoopHost,
    )
    .expect("LIR execution");
    assert_eq!(result, radix_lir_oracle::Outcome::Returned(vec![]));
    let verify = find_mir_function(&lowered, "verify");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, verify.id);
    assert!(stdout.is_empty());
}

#[test]
fn wide_space_axis_is_refused_by_host_lowerers() {
    let lowered = lower_source_to_mir(
        r#"
space Wide { axis u128 x ∈ [1, 2] }
fn demo() { for from Wide let p { assert p.x ≡ 1 } }
"#,
    );
    let err = radix_lir_lower::lower_program(&lowered.validated).expect_err("wide point axis");
    assert!(format!("{err:?}").contains("point-axis-type"), "{err:?}");
    let demo = find_mir_function(&lowered, "demo");
    let symbols = crate::clif_jit_test::clif_jit_symbols();
    let error = radix_mir_clif::emit_jit_function(&lowered.validated, &lowered.interner, &symbols, None, demo.id);
    assert!(matches!(error, Err(error) if format!("{error:?}").contains("point_wide_axis")));
}

#[test]
fn grouped_space_arg_extrema_lower_the_unkeyed_positions() {
    use radix_mir::{MirOptionOp, MirPlaceBase, MirValue, MirValueKind};
    use radix_types::MirCollectionOp;

    let lowered = lower_source_to_mir(
        r#"
space W {
    axis signed x ∈ [10, 20, 30]
    axis signed y ∈ [5, 7, 9]
    without x ≡ 20
    without x ≡ 10 and y ≡ 5
}
fn rows() → tensor<signed ∪ none, [3]> {
    return reduce via argmax from W at [i, j] per i let [x, y] ∴ when y ≡ 5 then 100 else 1
}
fn columns() → tensor<signed ∪ none, [3]> {
    return reduce via argmin from W at [i, j] per j let [x, y] ∴ x
}
"#,
    );
    for (name, coordinate) in [("rows", "j"), ("columns", "i")] {
        let function = find_mir_function(&lowered, name);
        let expected = function
            .locals
            .iter()
            .find(|local| {
                local
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == coordinate)
            })
            .expect("unkeyed position local")
            .id;
        assert!(function.blocks.iter().flat_map(|block| &block.statements).any(|statement| matches!(
            &statement.kind,
            MirStatementKind::Assign {
                place: MirPlace { base: MirPlaceBase::Temp(_), .. },
                value: MirValue { kind: MirValueKind::Operand(MirOperand::Place(MirPlace { base: MirPlaceBase::Local(id), .. })), .. },
            } if *id == expected
        )), "{name} must store its unkeyed coordinate as the winner");
        assert!(
            function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|statement| matches!(
                    &statement.kind,
                    MirStatementKind::Assign {
                        value: MirValue { kind: MirValueKind::Option(MirOptionOp::Some(_)), .. },
                        ..
                    }
                )),
            "{name} must wrap seen bucket values"
        );
        let types = lowered.validated.validation().types.as_table();
        let calls: Vec<_> = function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat) =>
                {
                    Some(call)
                }
                _ => None,
            })
            .collect();
        assert!(calls.len() >= 2, "{name} must create both the checked group tensor and result");
        for call in calls {
            let MirOperand::Temp(flat) = &call.args[1] else {
                panic!("flat bucket list must be a temporary")
            };
            let flat_ty = function
                .temps
                .iter()
                .find(|temp| temp.id == *flat)
                .expect("flat bucket list type")
                .ty
                .semantic_id();
            let Type::Array(cell) = types.get(flat_ty) else {
                panic!("flat bucket input must be an array")
            };
            assert!(
                matches!(types.get(*cell), Type::Option(_)),
                "optional result tensors must receive optional cells"
            );
        }
    }
    if std::env::var_os("FABER_DUMP_GROUPED_SPACE_ARG_MIR").is_some() {
        eprintln!("{}", radix_mir::dump_program(lowered.validated.program()));
    }
}

#[test]
fn space_map_lowers_dense_values_and_validity_under_membership() {
    let lowered = lower_source_to_mir(
        r#"
space Grid {
    axis size x ∈ [2, 4, 8]
    axis size y ∈ [1, 3, 4]
    without x ≡ 4 and y ≡ 3
}

fn observe() → record<values: tensor<signed, [3, 3]>, valid: tensor<bool, [3, 3]>> {
    return map from Grid at [i, j] let p → signed { return p.x * p.x * p.y }
}
"#,
    );
    if std::env::var_os("FABER_DUMP_SPACE_MAP_MIR").is_some() {
        eprintln!("{}", radix_mir::dump_program(lowered.validated.program()));
    }
    let function = find_mir_function(&lowered, "observe");
    let calls: Vec<_> = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|stmt| {
            if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind {
                Some(&call.intrinsic)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(
        calls
            .iter()
            .filter(|op| **op == &MirIntrinsic::Collection(MirCollectionOp::TensorCreate))
            .count(),
        2
    );
    assert_eq!(
        calls
            .iter()
            .filter(|op| **op == &MirIntrinsic::Collection(MirCollectionOp::TensorSet))
            .count(),
        2
    );
}

fn count_point_constructs(func: &crate::lower::MirFunction) -> usize {
    func.blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Point
            )
        })
        .count()
}

#[test]
fn host_space_loop_unused_binder_skips_point_construct() {
    let lowered = lower_source_to_mir(
        r#"
space Grid {
    axis size x ∈ [1, 2, 3]
    axis size y ∈ [10, 20]
    without x ≡ 2 and y ≡ 10
}

fn count_visits() → unsigned {
    mut unsigned visits ← 0
    for from Grid let p {
        visits ← visits + 1
    }
    return visits
}

fn demo() {
    assert count_visits() ≡ 5
}
"#,
    );
    let count_visits = find_mir_function(&lowered, "count_visits");
    assert_eq!(
        count_point_constructs(count_visits),
        0,
        "unused host space-loop binder must not construct a Point"
    );
    let demo = find_mir_function(&lowered, "demo");
    assert!(crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id).is_empty());
}

#[test]
fn host_space_loop_fields_and_destructuring_skip_point_construct() {
    let lowered = lower_source_to_mir(
        r#"
space Patch<size Side> {
    axis u32 edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
    fn samples() → u32 ∴ edge * edge * channels
}

space Patches = Patch<size 16>

fn write_tensor(mut tensor<u32, [3, 3]> out) {
    for from Patches at [i, j] let [edge, channels] {
        out[[i, j]] ← edge * edge * channels
    }
}

fn sum_fields() → u32 {
    mut u32 sum ← 0
    for from Patches let p {
        sum ← sum + p.edge * p.edge * p.channels
    }
    return sum
}

fn sum_method() → u32 {
    mut u32 sum ← 0
    for from Patches let p {
        sum ← sum + p.samples()
    }
    return sum
}

fn sum_destructured() → u32 {
    mut u32 sum ← 0
    for from Patches at [i, j] let [edge, channels] {
        sum ← sum + edge * edge * channels
    }
    return sum
}

fn demo() {
    assert sum_fields() ≡ 624
    assert sum_method() ≡ 624
    assert sum_destructured() ≡ 624
}
"#,
    );
    for name in ["write_tensor", "sum_fields", "sum_method", "sum_destructured"] {
        let func = find_mir_function(&lowered, name);
        assert_eq!(
            count_point_constructs(func),
            0,
            "{name} must not construct a Point when only reading axes or zero-arg domain methods"
        );
    }
    let demo = find_mir_function(&lowered, "demo");
    assert!(crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id).is_empty());
}

#[test]
fn host_space_loop_whole_point_use_materializes_point() {
    let lowered = lower_source_to_mir(
        r#"
space Grid {
    axis size x ∈ [2, 4]
    axis size y ∈ [1, 3]
}

fn eval_point(point<Grid> p) → unsigned {
    return p.x * 10 + p.y
}

fn sum_via_call() → unsigned {
    mut unsigned sum ← 0
    for from Grid let p {
        sum ← sum + eval_point(p)
    }
    return sum
}

fn sum_via_ordinal() → signed {
    mut signed sum ← 0
    for from Grid let p {
        sum ← sum + Grid.ordinal(p)
    }
    return sum
}

fn sum_via_alias() → unsigned {
    mut unsigned sum ← 0
    for from Grid let p {
        let _ q ← p
        sum ← sum + q.x + q.y
    }
    return sum
}

fn demo() {
    assert sum_via_call() ≡ 128
    assert sum_via_ordinal() ≡ 6
    assert sum_via_alias() ≡ 20
}
"#,
    );
    for name in ["sum_via_call", "sum_via_ordinal", "sum_via_alias"] {
        let func = find_mir_function(&lowered, name);
        assert!(
            count_point_constructs(func) >= 1,
            "{name} must still construct a Point when the whole binder is used"
        );
    }
    let demo = find_mir_function(&lowered, "demo");
    assert!(crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id).is_empty());
}

#[test]
fn host_space_loop_constrained_fields_preserve_filtering_without_point_construct() {
    let lowered = lower_source_to_mir(
        r#"
space Base {
    axis u32 x ∈ [1, 2, 3, 4]
    axis u32 y ∈ [1, 2, 3]
    without x ≡ 2 and y ≡ 2
}

space Filtered = Base { with x * y ≼ 6 }

fn filtered_sum() → u32 {
    mut u32 sum ← 0
    for from Filtered let p if p.y ≢ 3 {
        if p.x ≡ 4 { break }
        if p.x ≡ 1 { continue }
        sum ← sum + p.x * 10 + p.y
    }
    return sum
}

fn nested_sum() → u32 {
    mut u32 sum ← 0
    for from Filtered let [x, y] {
        for from Filtered let q {
            if q.x ≡ x and q.y ≡ y {
                sum ← sum + 1
            }
        }
    }
    return sum
}

fn demo() {
    assert filtered_sum() ≡ 84
    assert nested_sum() ≡ 8
}
"#,
    );
    for name in ["filtered_sum", "nested_sum"] {
        let func = find_mir_function(&lowered, name);
        assert_eq!(
            count_point_constructs(func),
            0,
            "{name} must not construct a Point for constrained host space loops reading fields"
        );
    }
    let demo = find_mir_function(&lowered, "demo");
    assert!(crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id).is_empty());
}

fn count_mir_converts(func: &crate::lower::MirFunction) -> usize {
    func.blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .filter(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::Convert(_))
            )
        })
        .count()
}

fn count_int_to_unsigned_converts(func: &crate::lower::MirFunction, types: &radix_types::TypeTable) -> usize {
    let int_id = types.primitive(radix_types::Primitive::Int);
    let unsigned_id = types.primitive(radix_types::Primitive::Unsigned);
    func.blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .filter(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(
                        &call.intrinsic,
                        MirIntrinsic::Convert(conv)
                            if types.equals(conv.source_ty.semantic_id(), int_id)
                                && types.equals(conv.target_ty.semantic_id(), unsigned_id)
                    )
            )
        })
        .count()
}

#[test]
fn size_range_space_traversal_and_lookup_avoid_runtime_conversions() {
    let lowered = lower_source_to_mir(
        r#"
space Large {
    axis size x ∈ 0 ‥ 257
    axis size y ∈ 0 ‥ 257
    without x ≡ 0
}

space Stepped {
    axis size x ∈ 10 ‥ 20 step 2
    axis size y ∈ 1 ‥ 4
    without x ≡ 12
}

space MixedMajorityUnsigned {
    axis size x ∈ 0 ‥ 257
    axis size y ∈ 0 ‥ 257
    axis signed z ∈ -1 ‥ 2
    without x ≡ 0
}

space High {
    axis size x ∈ 9223372036854775808 ‥ 9223372036854775812 step 2
}

fn large_count() → signed {
    return Large.length()
}

fn large_lookup(signed i) → point<Large> {
    return Large[i]
}

fn large_sum() → unsigned {
    mut unsigned total ← 0
    for from Large let p {
        total ← total + p.x + p.y
    }
    return total
}

fn stepped_count() → signed {
    return Stepped.length()
}

fn stepped_lookup(signed i) → point<Stepped> {
    return Stepped[i]
}

fn stepped_sum() → unsigned {
    mut unsigned total ← 0
    for from Stepped let p {
        total ← total + p.x + p.y
    }
    return total
}

fn mixed_count() → signed {
    return MixedMajorityUnsigned.length()
}

fn mixed_lookup(signed i) → point<MixedMajorityUnsigned> {
    return MixedMajorityUnsigned[i]
}

fn high_offset_sum() → unsigned {
    mut unsigned total ← 0
    for from High let p {
        total ← total + (p.x - 9223372036854775808)
    }
    return total
}

fn high_lookup(signed i) → point<High> {
    return High[i]
}

fn demo() {
    assert large_count() ≡ 65792
    let _ first ← large_lookup(0)
    assert first.x ≡ 1
    assert first.y ≡ 0
    let _ next_row ← large_lookup(257)
    assert next_row.x ≡ 2
    assert next_row.y ≡ 0
    assert large_sum() ≡ 16875648
    assert stepped_count() ≡ 12
    let _ s ← stepped_lookup(3)
    assert s.x ≡ 14
    assert s.y ≡ 1
    assert stepped_sum() ≡ 198
    let _ m ← mixed_lookup(0)
    assert m.x ≡ 1
    assert m.y ≡ 0
    assert m.z ≡ -1
    let _ h0 ← high_lookup(0)
    assert h0.x ≡ 9223372036854775808
    let _ h1 ← high_lookup(1)
    assert h1.x ≡ 9223372036854775810
    assert high_offset_sum() ≡ 2
}
"#,
    );

    for name in ["large_count", "large_lookup", "stepped_count", "stepped_lookup"] {
        let func = find_mir_function(&lowered, name);
        assert_eq!(
            count_mir_converts(func),
            0,
            "{name} must not emit MirIntrinsic::Convert for size range axes"
        );
    }

    // Loop bodies keep their own checked store conversion on the accumulator
    // (`i128 -> u64`), while axis decoding must emit zero `Int -> Unsigned` conversions.
    for name in ["large_sum", "stepped_sum", "high_offset_sum"] {
        let func = find_mir_function(&lowered, name);
        assert_eq!(
            count_int_to_unsigned_converts(func, lowered.validated.validation().types.as_table()),
            0,
            "{name} must not emit Int -> Unsigned MirIntrinsic::Convert for size range axes"
        );
    }

    for name in ["mixed_count", "mixed_lookup"] {
        let func = find_mir_function(&lowered, name);
        assert_eq!(
            count_mir_converts(func),
            1,
            "{name} should convert only the single signed axis instead of both size axes"
        );
    }

    let checked = find_mir_function(&lowered, "large_lookup");
    let trap = checked
        .blocks
        .iter()
        .find(|block| {
            matches!(block.terminator.kind, MirTerminatorKind::Unreachable)
                && block.statements.iter().any(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::RuntimeCall { call, .. }
                            if call.intrinsic == MirIntrinsic::Panic
                    )
                })
                && !block.statements.iter().any(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::Construct { aggregate, .. }
                            if aggregate.kind == MirAggregateKind::Point
                    )
                })
        })
        .expect("failed lookup traps without constructing a point");
    assert!(
        checked
            .blocks
            .iter()
            .filter(|block| {
                matches!(
                    block.terminator.kind,
                    MirTerminatorKind::Branch { else_block, .. } if else_block == trap.id
                )
            })
            .count()
            >= 2,
        "negative and out-of-bounds paths must both reach the trap"
    );

    let demo = find_mir_function(&lowered, "demo");
    assert!(crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id).is_empty());
}

#[test]
fn space_execution_limits_allow_wide_declaration_with_small_consumer() {
    let lowered = lower_source_to_mir(
        r#"
space Wide {
    axis size a ∈ 0 ‥ 4294967296
    axis size b ∈ 0 ‥ 4294967296
    axis size c ∈ 0 ‥ 4294967296
    axis size d ∈ 0 ‥ 4294967296
}
space Small { axis size x ∈ [1, 2] }
fn observe() → unsigned {
    mut unsigned count ← 0
    for from Small let p { count ← count + 1 }
    return count
}
"#,
    );
    let _ = find_mir_function(&lowered, "observe");
}

fn assert_space_execution_limit(source: &str, issue: &str, target: &str, limit: &str) {
    let errors = match try_lower_source_to_mir(source, crate::lower::MirLoweringOptions::default()) {
        Ok(_) => panic!("expected {issue}"),
        Err(errors) => errors,
    };
    assert!(
        errors
            .iter()
            .any(|error| error.issue == issue && error.message.contains(target) && error.message.contains(limit)),
        "errors: {errors:?}"
    );
}

#[test]
fn space_execution_limits_refuse_host_traversal_before_narrow_layout() {
    assert_space_execution_limit(
        r#"
space Wide {
    axis size a ∈ 0 ‥ 4294967296
    axis size b ∈ 0 ‥ 4294967296
    axis size c ∈ 0 ‥ 4294967296
    axis size d ∈ 0 ‥ 4294967296
}
fn observe() { for from Wide let p { } }
"#,
        "space_traversal_host_index_limit",
        "host",
        "9223372036854775807",
    );
}

#[test]
fn space_execution_limits_refuse_map_before_allocation() {
    assert_space_execution_limit(
        r#"
space Wide {
    axis size a ∈ 0 ‥ 4294967296
    axis size b ∈ 0 ‥ 4294967296
}

fn observe() → record<values: tensor<signed, [4294967296, 4294967296]>, valid: tensor<bool, [4294967296, 4294967296]>> {
    return map from Wide let p → signed { return 1 }
}
"#,
        "space_map_allocation_limit",
        "host",
        &isize::MAX.to_string(),
    );
}

#[test]
fn space_execution_limits_refuse_device_grid() {
    assert_space_execution_limit(
        r#"
space Wide {
    axis u32 x ∈ 0 ‥ 65536
    axis u32 y ∈ 0 ‥ 32768
}
@ kernel
@ public
fn total() → u32 {
    return reduce via sum from Wide at [i, j] thread lane let p { return p.x }
}
"#,
        "space_reduction_device_grid_limit",
        "device grid",
        "2147483647",
    );
}

#[test]
fn space_execution_limits_refuse_eight_byte_map_values() {
    assert_space_execution_limit(
        r#"
space Wide {
    axis size a ∈ 0 ‥ 1073741824
    axis size b ∈ 0 ‥ 1073741824
}
fn observe() → record<values: tensor<signed, [1073741824, 1073741824]>, valid: tensor<bool, [1073741824, 1073741824]>> {
    return map from Wide let p → signed { return 1 }
}
"#,
        "space_map_value_allocation_limit",
        "host",
        &(isize::MAX / 8).to_string(),
    );
}

#[test]
fn space_execution_limits_refuse_host_reduction() {
    assert_space_execution_limit(
        r#"
space Wide {
    axis size a ∈ 0 ‥ 4294967296
    axis size b ∈ 0 ‥ 4294967296
}
fn total() → unsigned { return reduce via sum from Wide let p { return p.a } }
"#,
        "space_reduction_host_index_limit",
        "host",
        "9223372036854775807",
    );
}

#[test]
fn space_execution_limits_refuse_four_byte_map_values() {
    assert_space_execution_limit(
        r#"
space Wide {
    axis size a ∈ 0 ‥ 2147483648
    axis size b ∈ 0 ‥ 1073741824
}
fn observe() → record<values: tensor<f32, [2147483648, 1073741824]>, valid: tensor<bool, [2147483648, 1073741824]>> {
    return map from Wide let p → f32 { return 1.0 }
}
"#,
        "space_map_value_allocation_limit",
        "host",
        &(isize::MAX / 4).to_string(),
    );
}

#[test]
fn function_space_device_lookup_is_refused_at_lowering_boundary() {
    // Semantic analysis currently refuses mapping lookup with E2039. Preserve a checked
    // ordinary lookup HIR and install mapping metadata to exercise the later device boundary.
    let source = r#"
space Values { axis u32 x ∈ [1, 2, 3] }
@ kernel
@ public
fn lookup_value(i32 i) → u32 { return Values[i].x }
"#;
    let options = crate::lower::MirLoweringOptions {
        kernel_lowering: crate::lower::KernelLowering::Device,
        ..crate::lower::MirLoweringOptions::default()
    };
    let errors = try_lower_source_to_mir_with_mapping(source, options, Some("Values"))
        .expect_err("mapping lookup must not become device code");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "function_space_device_lookup_not_yet" && error.message.contains("device")),
        "{errors:?}"
    );
}

#[test]
fn symbolic_space_lookup_and_point_queries_report_errors() {
    for (body, expected_issue) in [
        (
            "fn query(signed i) → point<Grid> { return Grid[i] }",
            "unsupported_mir_lowering_space_lookup_requires_a_concrete_domain_not_yet",
        ),
        (
            "fn query(point<Grid> p) → signed { return Grid.ordinal(p) }",
            "unsupported_mir_lowering_space_point_query_requires_a_concrete_dense_layout_not_yet",
        ),
        (
            "fn query(point<Grid> p) → list<signed, [1]> { return Grid.indices(p) }",
            "unsupported_mir_lowering_space_point_query_requires_a_concrete_dense_layout_not_yet",
        ),
    ] {
        let source = format!("space Grid {{ axis size x ∈ 0 ‥ 4 }}\n{body}\n");
        let errors = try_lower_source_to_mir_with_analysis_edit(
            &source,
            crate::lower::MirLoweringOptions::default(),
            |analysis, interner| {
                let id = space_def_id(analysis, interner, "Grid");
                let mut domain = analysis
                    .types
                    .space_domain(id)
                    .expect("Grid domain")
                    .clone();
                // Model an unspecialized size extent after semantic analysis so this test
                // reaches the exact MIR lowering boundary for each query independently.
                let extent = analysis
                    .types
                    .intern_index(IndexExpr::Param(interner.lookup("Grid").unwrap()));
                domain.axes[0].extent = extent;
                analysis.types.register_space_domain(id, domain);
            },
        )
        .expect_err("symbolic space query must fail lowering");
        assert!(errors.iter().any(|error| error.issue == expected_issue), "{body}: {errors:?}");
    }
}

#[test]
fn missing_space_domain_lookup_reports_error() {
    let source = "space Grid { axis size x ∈ 0 ‥ 4 }\nfn query(signed i) → point<Grid> { return Grid[i] }\n";
    let errors = try_lower_source_to_mir_with_analysis_edit(
        source,
        crate::lower::MirLoweringOptions::default(),
        |analysis, interner| {
            let id = space_def_id(analysis, interner, "Grid");
            analysis.types.remove_space_domain(id);
        },
    )
    .expect_err("missing space domain must fail lowering");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "unsupported_mir_lowering_space_lookup_requires_a_concrete_domain_not_yet"),
        "{errors:?}"
    );
}

#[test]
fn nested_point_axis_space_lowers_queries_host_traversal_and_declines_device_lane() {
    for body in [
        "fn query(signed i) → point<Link> { return Link[i] }",
        "fn query(point<Link> p) → signed { return Link.ordinal(p) }",
        "fn query(point<Link> p) → list<signed, [2]> { return Link.indices(p) }",
        "fn query() → signed { mut signed n ← 0\n for from Link let p { n ← n + 1 }\n return n }",
    ] {
        let source = format!(
            "space Worker {{ axis unsigned id ∈ 0 ‥ 4 }}\nspace Link {{ axis point<Worker> sender ∈ Worker\n axis point<Worker> receiver ∈ Worker }}\n{body}\n"
        );
        try_lower_source_to_mir_with_analysis_edit(&source, crate::lower::MirLoweringOptions::default(), |_, _| {})
            .unwrap_or_else(|errors| {
                panic!("expected nested point query/host traversal to lower cleanly for `{body}`, got: {errors:?}")
            });
    }

    let device_source = "space Worker { axis u32 id ∈ 0 ‥ 4 }\nspace Link { axis point<Worker> sender ∈ Worker\n axis point<Worker> receiver ∈ Worker }\n@ kernel\n@ public\nfn query() → u32 { return reduce via sum from Link at [i, j] thread lane let p ∴ p.sender.id }\n";
    let errors = try_lower_source_to_mir_with_analysis_edit(
        device_source,
        crate::lower::MirLoweringOptions::default(),
        |_, _| {},
    )
    .expect_err("device lane over nested point axis must decline explicitly");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "unsupported_mir_lowering_space_traversal_axis_domain_not_yet"),
        "{errors:?}"
    );
}

#[test]
fn mapping_closure_subset_identity_lowers() {
    let source = r#"
space Bit { axis bool value ∈ [false, true] }
space TrueBit = Bit { with value ≡ true }
space Logic = TrueBit → Bit
@ public
fn nested() → point<Logic> {
    return fn (point<TrueBit> x) ∴ x
}
@ public
fn apply() → bool {
    let point<Logic> f ← nested()
    return f(TrueBit[0]).value
}
"#;
    try_lower_source_to_mir(source, crate::lower::MirLoweringOptions::default())
        .expect("subset identity has a coordinate-preserving mapping");
}

#[test]
fn mapping_closure_inverse_has_bounded_refusal() {
    let lowered = lower_source_to_mir(
        r#"
space Bit { axis bool value ∈ [false, true] }
space Logic = Bit → Bit
space Holes { axis bool value ∈ [false, true] axis signed n ∈ [0, 1, 2] without n ≡ 1 }
space HoleMap = Holes → Bit
space Empty { axis bool value ∈ [false, true] without true }
space EmptyMap = Empty → Bit
space Large { axis signed value ∈ 0 … 299 }
space LargeMap = Large → Bit
fn refuse() → void {
    let point<LargeMap> large ← fn (point<Large> x) ∴ Bit[1]
    let _ ordinal ← LargeMap.ordinal(large)
}
fn verify() → void {
    let point<Logic> f ← fn (point<Bit> x) ∴ Bit[0]
    let point<Logic> i ← fn (point<Bit> x) ∴ x
    let point<Logic> n ← fn (point<Bit> x) ∴ when x.value then Bit[0] else Bit[1]
    let point<Logic> m ← fn (point<Bit> x) ∴ when ¬x.value then Bit[1] else Bit[0]
    let point<Logic> t ← fn (point<Bit> x) ∴ Bit[1]
    assert Logic.ordinal(f) ≡ 0
    assert Logic.ordinal(i) ≡ 1
    assert Logic.ordinal(n) ≡ 2
    assert Logic.ordinal(m) ≡ 2
    assert Logic.ordinal(t) ≡ 3
    let point<Logic> recovered ← Logic[Logic.ordinal(n)]
    assert recovered(Bit[0]).value ≡ n(Bit[0]).value
    assert recovered(Bit[1]).value ≡ n(Bit[1]).value
    let point<HoleMap> h ← fn (point<Holes> x) ∴ when x.value then Bit[1] else Bit[0]
    assert HoleMap.ordinal(h) ≡ 3
    let point<EmptyMap> e ← fn (point<Empty> x) ∴ Bit[1]
    assert EmptyMap.ordinal(e) ≡ 0
    let point<LargeMap> large ← fn (point<Large> x) ∴ Bit[1]
    assert large(Large[299]).value
    let point<LargeMap> indexed ← LargeMap[0]
    assert LargeMap.ordinal(indexed) ≡ 0
}
"#,
    );
    let refuse = find_mir_function(&lowered, "refuse");
    assert!(
        refuse
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. }
            if call.intrinsic == MirIntrinsic::Panic && call.args.iter().any(|arg| matches!(arg,
                MirOperand::Constant(MirConstant::String(symbol))
                    if lowered.interner.resolve(*symbol).contains("mapping ordinal: closure evaluation exceeds"))))
            })
    );
}

#[test]
fn mapping_inverse_refuses_scratch_only_affine_operands_without_losing_indexed_path() {
    let source = r#"
space Axis<size N> { axis size x ∈ 0 ‥ N }
space Bit { axis bool value ∈ [false, true] }
space InputMap<size N> = Axis<size N> → Bit
space OutputMap<size N> = Bit → Axis<size N>
space ScopedMap<size N> = Axis<size N> → Bit
space InputBound = InputMap<size 3>
space OutputBound = OutputMap<size 3>
space ScopedBound = ScopedMap<size 3>
fn input_ordinal(point<InputBound> f) → inf { return InputBound.ordinal(f) }
fn output_ordinal(point<OutputBound> f) → inf { return OutputBound.ordinal(f) }
fn scoped_ordinal(point<ScopedBound> f) → inf { return ScopedBound.ordinal(f) }
"#;
    let lowered = try_lower_source_to_mir_with_analysis_edit(
        source,
        crate::lower::MirLoweringOptions::default(),
        |analysis, interner| {
            for (name, bound, output) in [("InputMap", "InputBound", false), ("OutputMap", "OutputBound", true)] {
                let id = space_def_id(analysis, interner, name);
                let mut mapping = analysis
                    .types
                    .space_mapping(id)
                    .expect("mapping metadata")
                    .clone();
                let operand = if output {
                    &mut mapping.codomain
                } else {
                    &mut mapping.domain
                };
                let SpaceRef::Specialize { args, .. } = operand else {
                    panic!("specialized operand")
                };
                let [AppliedArg::Size(base)] = args.as_mut_slice() else {
                    panic!("size argument")
                };
                *base = analysis
                    .types
                    .intern_index(IndexExpr::Affine { base: *base, offset: 137 });
                analysis.types.register_space_mapping(id, mapping);

                let bound = space_def_id(analysis, interner, bound);
                let mut scratch = analysis.types.clone();
                let info = radix_types::space_mapping::mapping_operands(&SpaceRef::Named(bound), &mut scratch)
                    .expect("resolve affine specialization")
                    .expect("mapping");
                let operand = if output { &info.codomain } else { &info.domain };
                assert!(
                    !operand.refs_in_bounds(analysis.types.type_count(), analysis.types.index_count()),
                    "fixture must produce a scratch-only index"
                );
            }
            let id = space_def_id(analysis, interner, "ScopedMap");
            let mut mapping = analysis
                .types
                .space_mapping(id)
                .expect("mapping metadata")
                .clone();
            let SpaceRef::Specialize { args, .. } = &mapping.domain else {
                panic!("specialized operand")
            };
            let [AppliedArg::Size(param)] = args.as_slice() else {
                panic!("size argument")
            };
            let predicate = radix_types::space::SpacePredicateExpr::Binary {
                op: radix_types::space::SpacePredicateBinOp::Lt,
                lhs: Box::new(radix_types::space::SpacePredicateExpr::Axis(0)),
                rhs: Box::new(radix_types::space::SpacePredicateExpr::Value(
                    radix_types::space::SpaceAxisValue::SizeExpr(*param),
                )),
            };
            let span = (u32::MAX - 1, u32::MAX);
            analysis
                .types
                .register_space_refinement(span, predicate.clone());
            mapping.domain = SpaceRef::Refine { base: Box::new(mapping.domain), span };
            analysis.types.register_space_mapping(id, mapping);
            let bound = space_def_id(analysis, interner, "ScopedBound");
            let mut scratch = analysis.types.clone();
            let info = radix_types::space_mapping::mapping_operands(&SpaceRef::Named(bound), &mut scratch)
                .expect("resolve specialized overlay")
                .expect("mapping");
            assert!(
                info.domain
                    .refs_in_bounds(analysis.types.type_count(), analysis.types.index_count())
            );
            assert_ne!(
                info.refinements.get(&span),
                Some(&predicate),
                "fixture must substitute the scoped witness"
            );
            assert_eq!(
                analysis.types.space_refinement(span),
                Some(&predicate),
                "source witness must remain unchanged"
            );
        },
    )
    .expect("scratch-only affine operands must not panic or suppress the indexed path");
    for name in ["input_ordinal", "output_ordinal", "scoped_ordinal"] {
        let function = find_mir_function(&lowered, name);
        assert!(
            function.blocks.iter().any(|block| {
                let MirTerminatorKind::Branch { then_block, else_block, .. } = block.terminator.kind else {
                    return false;
                };
                let indexed = function.blocks.iter().find(|block| block.id == then_block);
                let closure = function.blocks.iter().find(|block| block.id == else_block);
                let payload = indexed.is_some_and(|block| block.statements.iter().any(|statement| {
                    matches!(&statement.kind, MirStatementKind::Assign { value, .. }
                        if matches!(&value.kind, MirValueKind::Operand(MirOperand::Place(place))
                            if matches!(place.projections.as_slice(), [MirProjection::Index(MirOperand::Constant(MirConstant::Int(1)))])))
                }));
                let refusal = closure.is_some_and(|block| block.statements.iter().any(|statement| {
                    matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. }
                        if call.intrinsic == MirIntrinsic::Panic && call.args.iter().any(|arg| matches!(arg,
                            MirOperand::Constant(MirConstant::String(symbol))
                                if lowered.interner.resolve(*symbol).contains("mapping ordinal: closure evaluation exceeds"))))
                }));
                payload && refusal
            }),
            "{name}: the indexed branch must extract the payload while the closure branch refuses"
        );
    }
}

fn count_duplicate_coordinate_traps(func: &crate::lower::MirFunction, interner: &radix_lexer::Interner) -> usize {
    func.blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .filter(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Panic
                        && call.args.iter().any(|arg| matches!(
                            arg,
                            MirOperand::Constant(MirConstant::String(sym))
                                if interner.resolve(*sym).contains("duplicate coordinate")
                        ))
            )
        })
        .count()
}

fn set_dyn_axis_symbolic_second_value(
    analysis: &mut SemanticResult,
    interner: &radix_lexer::Interner,
    space_name: &str,
    second_value: u64,
    flagged: bool,
) {
    let id = space_def_id(analysis, interner, space_name);
    let mut domain = analysis
        .types
        .space_domain(id)
        .expect("space domain")
        .clone();
    let idx = analysis
        .types
        .intern_index(IndexExpr::Literal(second_value));
    domain.axes[0].domain = SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(4), SpaceAxisValue::SizeExpr(idx)]);
    domain.axes[0].requires_runtime_uniqueness_check = flagged;
    analysis.types.register_space_domain(id, domain);
}

#[test]
fn runtime_uniqueness_check_emitted_when_flagged_and_omitted_when_concrete() {
    let source = r#"
space Dyn {
    axis size edge ∈ [4, 8]
}

fn make_const() → point<Dyn> {
    return point<Dyn> { edge ← 4 }
}

fn is_member(point<Dyn> p) → bool {
    return p ∈ Dyn
}

fn lookup_at(signed i) → point<Dyn> {
    return Dyn[i]
}

fn ordinal_of(point<Dyn> p) → signed {
    return Dyn.ordinal(p)
}

fn indices_of(point<Dyn> p) → list<signed, [1]> {
    return Dyn.indices(p)
}

fn iterate_sum() → unsigned {
    mut unsigned total ← 0
    for from Dyn let p {
        total ← total + p.edge
    }
    return total
}

fn cap_of() → signed {
    return Dyn.capacity()
}

fn shape_of() → list<signed, [1]> {
    return Dyn.shape()
}

fn len_of() → signed {
    return Dyn.length()
}
"#;
    let fns = [
        "make_const",
        "is_member",
        "lookup_at",
        "ordinal_of",
        "indices_of",
        "iterate_sum",
        "cap_of",
        "shape_of",
        "len_of",
    ];

    // 1. Concrete domain (requires_runtime_uniqueness_check == false): zero duplicate checks emitted.
    let concrete =
        try_lower_source_to_mir(source, crate::lower::MirLoweringOptions::default()).expect("concrete lowering");
    for name in fns {
        let func = find_mir_function(&concrete, name);
        assert_eq!(
            count_duplicate_coordinate_traps(func, &concrete.interner),
            0,
            "{name}: concrete list axis must not emit runtime duplicate-coordinate checks"
        );
    }

    // 2. Flagged symbolic list domain (requires_runtime_uniqueness_check == true): check emitted everywhere.
    let flagged = try_lower_source_to_mir_with_analysis_edit(
        source,
        crate::lower::MirLoweringOptions::default(),
        |analysis, interner| set_dyn_axis_symbolic_second_value(analysis, interner, "Dyn", 8, true),
    )
    .expect("flagged lowering");
    for name in fns {
        let func = find_mir_function(&flagged, name);
        assert_eq!(
            count_duplicate_coordinate_traps(func, &flagged.interner),
            1,
            "{name}: flagged symbolic list axis must emit exactly one runtime duplicate-coordinate trap"
        );
    }
}

#[test]
fn runtime_uniqueness_check_clif_executes_distinct_and_traps_on_duplicate() {
    let source = r#"
space Dyn {
    axis size edge ∈ [4, 8]
}

fn verify_construct() {
    let point<Dyn> p ← point<Dyn> { edge ← 4 }
    assert p.edge ≡ 4
}

fn verify_member() {
    let point<Dyn> p ← Dyn[0]
    assert p ∈ Dyn
}

fn verify_lookup() {
    let point<Dyn> p ← Dyn[1]
    assert p.edge ≡ 8
}

fn verify_ordinal() {
    let point<Dyn> p ← Dyn[1]
    assert Dyn.ordinal(p) ≡ 1
}

fn verify_indices() {
    let point<Dyn> p ← Dyn[1]
    let list<signed, [1]> idx ← Dyn.indices(p)
    assert idx[0] ≡ 1
}

fn verify_iterate() {
    mut unsigned total ← 0
    for from Dyn let p {
        total ← total + p.edge
    }
    assert total ≡ 12
}

fn verify_introspect() {
    assert Dyn.capacity() ≡ 2
    assert Dyn.length() ≡ 2
    let list<signed, [1]> s ← Dyn.shape()
    assert s[0] ≡ 2
}
"#;
    let entry_fns = [
        "verify_construct",
        "verify_member",
        "verify_lookup",
        "verify_ordinal",
        "verify_indices",
        "verify_iterate",
        "verify_introspect",
    ];

    // Distinct runtime values ([4, 8] with uniqueness check enabled) must succeed on CLIF JIT.
    let distinct = try_lower_source_to_mir_with_analysis_edit(
        source,
        crate::lower::MirLoweringOptions::default(),
        |analysis, interner| set_dyn_axis_symbolic_second_value(analysis, interner, "Dyn", 8, true),
    )
    .expect("distinct flagged lowering");
    for name in entry_fns {
        let func = find_mir_function(&distinct, name);
        let result =
            crate::clif_jit_test::run_clif_jit_function_catch_abort(&distinct.validated, &distinct.interner, func.id);
        assert!(result.is_ok(), "{name}: distinct values [4, 8] must succeed, got {result:?}");
    }

    // Colliding runtime values ([4, 4] with uniqueness check enabled) must trap on CLIF JIT.
    let colliding = try_lower_source_to_mir_with_analysis_edit(
        source,
        crate::lower::MirLoweringOptions::default(),
        |analysis, interner| set_dyn_axis_symbolic_second_value(analysis, interner, "Dyn", 4, true),
    )
    .expect("colliding flagged lowering");
    for name in entry_fns {
        let func = find_mir_function(&colliding, name);
        let result =
            crate::clif_jit_test::run_clif_jit_function_catch_abort(&colliding.validated, &colliding.interner, func.id);
        let message = match result {
            Err(message) => message,
            Ok(_) => panic!("{name}: colliding values [4, 4] must trap"),
        };
        assert!(
            message.contains("duplicate coordinate"),
            "{name}: expected duplicate coordinate trap, got: {message}"
        );
    }
}

#[test]
fn runtime_uniqueness_check_handles_runtime_scalar_parameter_size_expr() {
    let source = r#"
space Dyn {
    axis size edge ∈ [4, 8]
}

fn build_with_runtime_side(unsigned side, unsigned coord) → unsigned {
    let point<Dyn> p ← point<Dyn> { edge ← coord }
    return p.edge
}

fn call_distinct() {
    assert build_with_runtime_side(8, 4) ≡ 4
}

fn call_colliding() {
    assert build_with_runtime_side(4, 4) ≡ 4
}
"#;
    let lowered = try_lower_source_to_mir_with_analysis_edit(
        source,
        crate::lower::MirLoweringOptions::default(),
        |analysis, interner| {
            let id = space_def_id(analysis, interner, "Dyn");
            let mut domain = analysis.types.space_domain(id).expect("Dyn domain").clone();
            let runtime_side =
                analysis
                    .types
                    .intern_index(IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarParameter {
                        parameter: 0,
                    }));
            domain.axes[0].domain =
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(4), SpaceAxisValue::SizeExpr(runtime_side)]);
            domain.axes[0].requires_runtime_uniqueness_check = true;
            analysis.types.register_space_domain(id, domain);
        },
    )
    .expect("runtime ScalarParameter size expression must lower cleanly");

    let build = find_mir_function(&lowered, "build_with_runtime_side");
    assert_eq!(
        count_duplicate_coordinate_traps(build, &lowered.interner),
        1,
        "build_with_runtime_side must emit exactly one runtime duplicate-coordinate trap"
    );

    let distinct = find_mir_function(&lowered, "call_distinct");
    assert!(
        crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, distinct.id)
            .is_ok(),
        "runtime side = 8 for [4, Side] must succeed"
    );

    let colliding = find_mir_function(&lowered, "call_colliding");
    let message = match crate::clif_jit_test::run_clif_jit_function_catch_abort(
        &lowered.validated,
        &lowered.interner,
        colliding.id,
    ) {
        Err(msg) => msg,
        Ok(_) => panic!("runtime side = 4 for [4, Side] must trap"),
    };
    assert!(
        message.contains("duplicate coordinate"),
        "expected duplicate coordinate trap for side = 4, got: {message}"
    );
}

#[test]
fn runtime_uniqueness_check_resolves_hidden_and_source_scalar_parameters() {
    use radix_mir::{MirParam, MirParamMode, MirPlaceBase};

    let mut types = TypeTable::new();
    let unsigned = types.primitive(Primitive::Unsigned);
    let unsigned_mir = MirType::semantic(unsigned);
    let hidden_idx = types.intern_index(IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarParameter {
        parameter: 2,
    }));
    let source_idx = types.intern_index(IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarParameter {
        parameter: 0,
    }));
    let extent = types.intern_index(IndexExpr::Literal(2));

    let run_case = |param_idx: radix_types::IndexId| -> Option<MirLocalId> {
        let mut builder = FunctionBuilder::new(&types);
        let span = Span::default();
        let entry = builder.fresh_block(span);
        builder.switch_to(entry);
        // Model a method: param 0 = receiver, param 1 = source arg 0, param 2 = hidden size carrier.
        builder.signature.formal_parameter_offset = 1;
        builder.signature.hidden_size_start = Some(2);
        for local_idx in 0..3_u32 {
            let local = builder.next_local_id();
            assert_eq!(local.0, local_idx);
            builder.storage.params.push(MirParam {
                local,
                name: None,
                ty: unsigned_mir,
                mode: MirParamMode::Owned,
                span,
            });
            builder
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty: unsigned_mir, mutable: false, span });
        }
        let axis = SpaceAxisSpec {
            def_id: DefId(1),
            origin: None,
            name: radix_lexer::Symbol(1),
            order: 0,
            ty: unsigned,
            domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(4), SpaceAxisValue::SizeExpr(param_idx)]),
            extent,
            requires_runtime_uniqueness_check: true,
        };
        assert!(
            builder
                .emit_space_axis_uniqueness_checks(&[axis], span)
                .is_some(),
            "emission must succeed without out-of-range parameter indexing"
        );
        builder.terminate_open_current(MirTerminatorKind::Return(None), span);
        let blocks = builder.finish_blocks();
        blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .find_map(|stmt| match &stmt.kind {
                MirStatementKind::Assign { value, .. } => match &value.kind {
                    MirValueKind::Binary { op: MirBinOp::NotEq, rhs: MirOperand::Place(place), .. } => match place.base
                    {
                        MirPlaceBase::Local(local) => Some(local),
                        MirPlaceBase::Temp(_) => None,
                    },
                    _ => None,
                },
                _ => None,
            })
    };

    assert_eq!(
        run_case(hidden_idx),
        Some(MirLocalId(2)),
        "hidden size carrier already includes the receiver offset and must read MIR param 2"
    );
    assert_eq!(
        run_case(source_idx),
        Some(MirLocalId(1)),
        "source scalar parameter must add formal_parameter_offset and read MIR param 1"
    );
}

fn run_virtual_group_f32(
    program: &radix_kir::Program,
    input: Option<(&[f32], u32)>,
    out_len: usize,
) -> (Vec<f32>, bool) {
    use radix_kir::{ConstantValue, NamedExtents, Type, printer::BindingSource};
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    use std::collections::BTreeMap;

    let extents = NamedExtents::new();
    let output = if input.is_some() { "b1" } else { "b0" };
    let mut buffers = BTreeMap::from([(output.to_owned(), vec![0u8; out_len * 4])]);
    let mut widths = BTreeMap::from([(output.to_owned(), 4u32)]);
    if let Some((values, _)) = input {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        buffers.insert("b0".to_owned(), bytes);
        widths.insert("b0".to_owned(), 4);
    }
    for scratch in &program.scratch {
        let Type::Scalar(ty) = scratch.elem else {
            panic!("scalar scratch")
        };
        let bytes = scratch.len.eval(&extents).expect("scratch extent") as usize * ty.size_bytes() as usize;
        widths.insert(scratch.name.clone(), ty.size_bytes());
        buffers.insert(scratch.name.clone(), vec![0; bytes.max(4)]);
    }
    let mut faulted = false;
    for stage in 0..program.stages.len() {
        let compiled = compile_lane_stage(program, &radix_kir::Target::cranelift(), stage).expect("CPU KIR stage");
        let snapshots = buffers.clone();
        let mut inline: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::Constants(block) => block
                    .pack(|value| match value {
                        ConstantValue::Window(_) => {
                            Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                        }
                        ConstantValue::Extent { buffer, axis } if buffer == "b0" && *axis == 0 => {
                            let (_, len) = input.expect("input extent");
                            Ok(len.to_le_bytes().to_vec())
                        }
                        other => panic!("unexpected constant {other:?}"),
                    })
                    .expect("constants"),
                BindingSource::FaultRecord => vec![0; 32],
                _ => Vec::new(),
            })
            .collect();
        let mut args = Vec::new();
        for (i, binding) in compiled.stage.bindings.iter().enumerate() {
            let name = match &binding.source {
                BindingSource::Param(param) => Some(param.name()),
                BindingSource::Scratch(name) => Some(name.as_str()),
                _ => None,
            };
            if let Some(name) = name {
                let read = &snapshots[name];
                let write = buffers.get_mut(name).expect("writable buffer");
                args.push(PackedArgRepr {
                    read: read.as_ptr(),
                    scratch: write.as_mut_ptr(),
                    len: write.len(),
                    element: widths[name],
                });
            } else {
                let bytes = &mut inline[i];
                args.push(PackedArgRepr {
                    read: bytes.as_mut_ptr(),
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 4,
                });
            }
        }
        let (workgroup, grid) = compiled.stage.launch.eval(&extents).expect("launch");
        let mut status = [0; 4];
        // SAFETY: all argument buffers remain alive and sized for the stage during the call.
        unsafe { (compiled.entry())(0, workgroup[0] * grid[0], args.as_ptr(), args.len(), status.as_mut_ptr()) };
        faulted |= status[0] != radix_kir_clif::abi::STATUS_OK;
        for (binding, bytes) in compiled.stage.bindings.iter().zip(&inline) {
            if matches!(binding.source, BindingSource::FaultRecord) {
                faulted |= u32::from_le_bytes(bytes[..4].try_into().unwrap()) != 0;
            }
        }
    }
    let out = buffers[output]
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    (out, faulted)
}

#[test]
fn virtual_space_grouped_sum_glyph_and_word_match_oracle_and_emit_clean_metal() {
    let unit = lower_source_to_mir(
        r#"
space Samples {
    axis i32 row ∈ [10, 20]
    axis i32 col ∈ [1, 2]
    axis i32 value ∈ [1, 2, 4]

    without row ≡ 20 and col ≡ 1
    without col ≡ 2 and value ≡ 2
}

space MaskedFault {
    axis i32 row ∈ [10, 20]
    axis i32 col ∈ [1, 2]
    axis i32 value ∈ [1, 2, 4]

    without row ≡ 20 and col ≡ 1
    without value ≡ 4
}

space Wide {
    axis i32 r ∈ [0, 1]
    axis i32 c ∈ [0, 1]
    axis i32 x ∈ 0 ‥ 25

    without r ≡ 1 and c ≡ 0
    without c ≡ 1 and x ≡ 24
}

@ public
kernel totals() → tensor<f32, [2, 2]> {
    return ∑ from Samples at [i, j, k] per [i, j] thread lane let p ∴ p.value ↦ f32
}

@ public
kernel totals_word() → tensor<f32, [2, 2]> {
    return reduce via sum from Samples at [i, j, k] per [i, j] thread lane let p ∴ p.value ↦ f32
}

@ public
kernel row_totals() → tensor<f32, [2]> {
    return ∑ from Samples at [i, j, k] per [i] thread lane let p ∴ p.value ↦ f32
}

@ public
kernel indexed_totals(tensor<f32, [3]> table) → tensor<f32, [2, 2]> {
    return ∑ from Samples at [i, j, k] per [i, j] thread lane let p ∴ table[k]
}

@ public
kernel masked_fault_totals(tensor<f32, [2]> small) → tensor<f32, [2, 2]> {
    return ∑ from MaskedFault at [i, j, k] per [i, j] thread lane let p ∴ small[k]
}

@ public
kernel multi_chunk_totals() → tensor<f32, [2, 2]> {
    return ∑ from Wide at [i, j, k] per [i, j] thread lane let p ∴ p.x ↦ f32
}
"#,
    );
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &unit.validated,
        &unit.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &unit.device_function_metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("grouped sum device program");
    assert_eq!(device.kernels.len(), 6);

    let table = [10.0_f32, 20.0, 40.0];
    let small = [10.0_f32, 20.0];
    for (kernel, emission) in device.kernels.iter().zip(&emissions) {
        let function = unit
            .validated
            .program()
            .functions
            .iter()
            .find(|function| function.id == kernel.function)
            .expect("function");
        let name = unit.interner.resolve(function.name.expect("source name"));
        let (expected, input, expect_staged): (Vec<f32>, Option<(&[f32], u32)>, bool) = match name {
            "totals" | "totals_word" => (vec![7.0, 5.0, 0.0, 5.0], None, false),
            "row_totals" => (vec![12.0, 5.0], None, false),
            "indexed_totals" => (vec![70.0, 50.0, 0.0, 50.0], Some((&table, 3)), false),
            "masked_fault_totals" => (vec![30.0, 30.0, 0.0, 30.0], Some((&small, 2)), true),
            "multi_chunk_totals" => (vec![300.0, 276.0, 0.0, 276.0], None, false),
            other => panic!("unexpected kernel {other}"),
        };

        let cpu = radix_kir_lower::profile::lower_kernel(
            &unit.validated,
            &unit.device_function_metadata,
            kernel,
            emission,
            &radix_kir::Target::cranelift(),
            radix_kir::Determinism::Deterministic,
        )
        .unwrap_or_else(|e| panic!("CPU KIR {name}: {e:?}"));
        radix_kir::validate(&cpu[0], &radix_kir::Target::cranelift()).unwrap();
        let (actual, faulted) = run_virtual_group_f32(&cpu[0], input, expected.len());
        assert!(!faulted, "kernel {name} faulted unexpectedly");
        assert_eq!(actual, expected, "kernel {name} mismatch");

        let metal_kir = radix_kir_lower::profile::lower_kernel(
            &unit.validated,
            &unit.device_function_metadata,
            kernel,
            emission,
            &radix_kir::Target::metal(),
            radix_kir::Determinism::Deterministic,
        )
        .unwrap_or_else(|e| panic!("Metal KIR {name}: {e:?}"));
        let program = &metal_kir[0];
        radix_kir::validate(program, &radix_kir::Target::metal()).unwrap();
        let staged = program
            .scratch
            .iter()
            .any(|s| s.name == "virtual_terms" || s.name == "virtual_membership");
        assert_eq!(staged, expect_staged, "kernel {name} scratch: {:?}", program.scratch);
        let partials = program
            .scratch
            .iter()
            .find(|s| s.name == "virtual_group_partials")
            .unwrap_or_else(|| panic!("kernel {name} missing virtual_group_partials"));
        let extents = radix_kir::NamedExtents::new();
        if name == "totals" {
            assert_eq!(partials.len.eval(&extents).unwrap(), 4);
            use radix_kir::printer::Printer as _;
            let printed = faber_emit_metal::kir::MetalPrinter
                .print(program, &radix_kir::Target::metal())
                .expect("Metal MSL print");
            let msl = printed.artifact.text().expect("Metal MSL text");
            assert!(!msl.contains("virtual_terms"), "{msl}");
            assert!(!msl.contains("virtual_membership"), "{msl}");
            assert!(msl.contains("virtual_group_partials"), "{msl}");
            println!("=== EMITTED METAL FOR totals() ===\n{msl}");
        }
    }
}

#[test]
fn point_receiver_queries_execute_on_clif_jit_for_filtered_and_mapping_points() {
    let filtered = lower_source_to_mir(
        r#"
space Filtered {
    axis unsigned id ∈ [10, 20, 30]
    without id ≡ 20
}

fn demo() {
    let point<Filtered> p ← Filtered[1]
    assert p.id ≡ 30
    assert p.indices()[0] ≡ 2
    assert p.indices()[0] ≡ Filtered.indices(p)[0]
    assert p.ordinal() ≡ 1
    assert p.ordinal() ≡ Filtered.ordinal(p)

    let point<Filtered> first ← Filtered[0]
    assert first.id ≡ 10
    assert first.indices()[0] ≡ 0
    assert first.ordinal() ≡ 0
}
"#,
    );
    let demo = find_mir_function(&filtered, "demo");
    assert!(crate::clif_jit_test::run_clif_jit_function(&filtered.validated, &filtered.interner, demo.id).is_empty());

    let mappings = lower_source_to_mir(
        r#"
space Bit { axis bool value ∈ [false, true] }
space Logic = Bit → Bit
space Address { axis size i ∈ 0 ‥ 1024 }
space Register = Address → Bit
space Large { axis signed value ∈ 0 … 299 }
space LargeMap = Large → Bit

fn refuse_closure_ordinal() → void {
    let point<LargeMap> large ← fn (point<Large> x) ∴ Bit[1]
    let _ ord ← large.ordinal()
}

fn wide_ordinal_matches() → bool {
    let unsigned[1024] wide_n ← 17
    let point<Register> wide ← Register[wide_n]
    let unsigned[1024] via_point ← wide.ordinal()
    let unsigned[1024] via_space ← Register.ordinal(wide)
    return via_point ≡ via_space
}

fn verify_mappings() {
    let point<Logic> indexed ← Logic[2]
    assert indexed.ordinal() ≡ 2
    assert indexed.ordinal() ≡ Logic.ordinal(indexed)

    let point<Logic> negated ← fn (point<Bit> x) ∴ when x.value then Bit[0] else Bit[1]
    assert negated.ordinal() ≡ 2
    assert negated.ordinal() ≡ Logic.ordinal(negated)

    let point<Bit → Bit> inline_fn ← fn (point<Bit> x) ∴ Bit[1]
    assert inline_fn.ordinal() ≡ 3
}
"#,
    );

    // Confirm both wide mapping queries lower with identical unsigned[1024] result types.
    let wide = find_mir_function(&mappings, "wide_ordinal_matches");
    let wide_point_locals: Vec<_> = wide
        .locals
        .iter()
        .filter(|local| {
            local
                .name
                .is_some_and(|name| matches!(mappings.interner.resolve(name), "via_point" | "via_space"))
        })
        .map(|local| (mappings.interner.resolve(local.name.unwrap()), local.ty))
        .collect();
    assert_eq!(wide_point_locals.len(), 2, "{wide_point_locals:?}");
    assert_eq!(wide_point_locals[0].1, wide_point_locals[1].1);

    let refuse = find_mir_function(&mappings, "refuse_closure_ordinal");
    assert!(
        refuse
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Panic && call.args.iter().any(|arg| matches!(arg,
                        MirOperand::Constant(MirConstant::String(symbol))
                            if mappings.interner.resolve(*symbol).contains("mapping ordinal: closure evaluation exceeds"))))
            })
    );
}

fn count_point_membership_traps(func: &crate::lower::MirFunction, interner: &radix_lexer::Interner) -> usize {
    func.blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .filter(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Panic
                        && call.args.iter().any(|arg| matches!(
                            arg,
                            MirOperand::Constant(MirConstant::String(sym))
                                if interner.resolve(*sym).contains("point coordinate fails space membership")
                        ))
            )
        })
        .count()
}

fn find_point_membership_trap_block(
    func: &crate::lower::MirFunction,
    interner: &radix_lexer::Interner,
) -> Option<crate::lower::MirBlockId> {
    func.blocks.iter().find_map(|block| {
        block
            .statements
            .iter()
            .any(|stmt| {
                matches!(
                    &stmt.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if call.intrinsic == MirIntrinsic::Panic
                            && call.args.iter().any(|arg| matches!(
                                arg,
                                MirOperand::Constant(MirConstant::String(sym))
                                    if interner.resolve(*sym).contains("point coordinate fails space membership")
                            ))
                )
            })
            .then_some(block.id)
    })
}

fn assert_traps_on_point_membership(lowered: &crate::lower::LoweredMirUnit<'static>, fn_name: &str) {
    let func = find_mir_function(lowered, fn_name);
    let result =
        crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, func.id);
    let message = match result {
        Err(message) => message,
        Ok(_) => panic!("{fn_name}: expected point membership trap, but execution succeeded"),
    };
    assert!(
        message.contains("point coordinate fails space membership"),
        "{fn_name}: expected point membership failure message, got: {message}"
    );
}

#[test]
fn unresolved_point_membership_lowers_single_trap_before_host_store() {
    let source = r#"
space Worker { axis unsigned id ∈ 0 ‥ 8 }
space Senior = Worker { with id ≽ 4 }

fn takes_senior(point<Senior> s) → unsigned {
    return s.id
}

fn proven_subset(point<Senior> senior) → point<Worker> {
    let point<Worker> w ← senior
    return w
}

fn guarded_path(point<Senior> known, point<Worker> worker) → unsigned {
    if worker ∈ Senior {
        let point<Senior> guarded ← worker
        return known.id + guarded.id
    }
    return known.id
}

fn dynamic_let(point<Worker> worker) → point<Senior> {
    let point<Senior> s ← worker
    return s
}

fn dynamic_assign(point<Senior> initial, point<Worker> worker) → point<Senior> {
    mut point<Senior> s ← initial
    s ← worker
    return s
}

fn dynamic_arg(point<Worker> worker) → unsigned {
    return takes_senior(worker)
}

fn dynamic_return(point<Worker> worker) → point<Senior> {
    return worker
}

fn dynamic_selected_store(bool pick, point<Worker> a, point<Worker> b) → point<Senior> {
    let point<Worker> chosen ← when pick then a else b
    let point<Senior> s ← chosen
    return s
}

class Counter {
    mut unsigned count
}

fn next_worker(mut Counter calls, unsigned id) → point<Worker> {
    calls.count ← calls.count + 1
    return Worker[id]
}

fn verify_passing_and_coordinate_preservation() {
    let point<Worker> pass_worker ← Worker[6]
    let point<Senior> via_let ← dynamic_let(pass_worker)
    assert via_let.id ≡ 6

    let point<Senior> seed ← Senior[0]
    let point<Worker> widened ← proven_subset(seed)
    assert widened.id ≡ 4
    assert Worker.ordinal(widened) ≡ 4

    let point<Senior> via_assign ← dynamic_assign(seed, pass_worker)
    assert via_assign.id ≡ 6

    assert dynamic_arg(pass_worker) ≡ 6
    assert dynamic_return(pass_worker).id ≡ 6
    assert dynamic_selected_store(true, pass_worker, Worker[2]).id ≡ 6
    assert guarded_path(seed, pass_worker) ≡ 10
    assert guarded_path(seed, Worker[2]) ≡ 4

    mut Counter calls ← Counter { count ← 0 }
    let point<Senior> s1 ← next_worker(mut calls, 6)
    assert s1.id ≡ 6
    assert calls.count ≡ 1

    mut point<Senior> slot ← Senior[0]
    slot ← next_worker(mut calls, 7)
    assert slot.id ≡ 7
    assert calls.count ≡ 2

    assert takes_senior(next_worker(mut calls, 5)) ≡ 5
    assert calls.count ≡ 3
}

fn trap_let() {
    let point<Worker> bad ← Worker[2]
    dynamic_let(bad)
}

fn trap_assign() {
    let point<Senior> seed ← Senior[0]
    let point<Worker> bad ← Worker[2]
    dynamic_assign(seed, bad)
}

fn trap_arg() {
    let point<Worker> bad ← Worker[2]
    dynamic_arg(bad)
}

fn trap_return() {
    let point<Worker> bad ← Worker[2]
    dynamic_return(bad)
}

fn trap_selected_store() {
    let point<Worker> ok ← Worker[6]
    let point<Worker> bad ← Worker[2]
    dynamic_selected_store(false, ok, bad)
}
"#;
    let lowered = try_lower_source_to_mir(source, crate::lower::MirLoweringOptions::default())
        .expect("host point stores with unresolved membership must lower cleanly");

    // Emitted MIR comparison: zero checks on proven paths, exactly one check on unresolved paths.
    assert_eq!(
        count_point_membership_traps(find_mir_function(&lowered, "proven_subset"), &lowered.interner),
        0,
        "proven subset store must emit zero membership traps"
    );
    assert_eq!(
        count_point_membership_traps(find_mir_function(&lowered, "guarded_path"), &lowered.interner),
        0,
        "guard-narrowed store must emit zero extra membership traps"
    );
    for fn_name in [
        "dynamic_let",
        "dynamic_assign",
        "dynamic_arg",
        "dynamic_return",
        "dynamic_selected_store",
    ] {
        assert_eq!(
            count_point_membership_traps(find_mir_function(&lowered, fn_name), &lowered.interner),
            1,
            "{fn_name} must emit exactly one membership trap"
        );
    }

    // Verify dynamic_assign traps strictly BEFORE writing to destination local `s`.
    let assign_fn = find_mir_function(&lowered, "dynamic_assign");
    let s_local = assign_fn
        .locals
        .iter()
        .find(|local| {
            local
                .name
                .is_some_and(|sym| lowered.interner.resolve(sym) == "s")
        })
        .expect("dynamic_assign must have local `s`")
        .id;
    let trap_block = find_point_membership_trap_block(assign_fn, &lowered.interner)
        .expect("dynamic_assign must have a membership trap block");
    let check_branch_block = assign_fn
        .blocks
        .iter()
        .find(|block| {
            matches!(
                &block.terminator.kind,
                MirTerminatorKind::Branch { else_block, .. } if *else_block == trap_block
            )
        })
        .expect("trap block must be targeted by a membership branch");
    let MirTerminatorKind::Branch { then_block: pass_block, .. } = check_branch_block.terminator.kind else {
        unreachable!();
    };
    let s_writes: Vec<_> = assign_fn
        .blocks
        .iter()
        .flat_map(|block| {
            block
                .statements
                .iter()
                .enumerate()
                .filter_map(move |(idx, stmt)| match &stmt.kind {
                    MirStatementKind::Assign { place: destination, .. }
                        if destination.base == crate::lower::MirPlaceBase::Local(s_local)
                            && destination.projections.is_empty() =>
                    {
                        Some((block.id, idx))
                    }
                    _ => None,
                })
        })
        .collect();
    assert_eq!(
        s_writes.len(),
        2,
        "expected initial store plus guarded overwrite to `s`, got: {s_writes:?}"
    );
    assert_eq!(
        s_writes[0].0,
        crate::lower::MirBlockId(0),
        "initial store to `s` must run in entry block before the membership check"
    );
    assert_eq!(
        s_writes[1].0, pass_block,
        "overwrite `s ← worker` must be published only in the passing branch block, not before trapping"
    );

    // Live CLIF JIT execution: passing values, coordinate preservation, single evaluation.
    let verify = find_mir_function(&lowered, "verify_passing_and_coordinate_preservation");
    assert!(
        crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, verify.id,)
            .is_ok(),
        "passing dynamic point stores, Senior[0] -> Worker ID 4, and single eval must succeed on CLIF JIT"
    );

    // Live CLIF JIT execution: failing dynamic keys trap at every host store boundary.
    for trap_fn in [
        "trap_let",
        "trap_assign",
        "trap_arg",
        "trap_return",
        "trap_selected_store",
    ] {
        assert_traps_on_point_membership(&lowered, trap_fn);
    }
}

#[test]
fn unresolved_point_membership_refuses_device_lowering() {
    let device_source = r#"
space Worker { axis u32 id ∈ 0 ‥ 8 }
space Senior = Worker { with id ≽ 4 }
@ kernel
@ public
fn narrow_device(point<Worker> worker) → u32 {
    let point<Senior> s ← worker
    return s.id
}
"#;
    let options = crate::lower::MirLoweringOptions {
        kernel_lowering: crate::lower::KernelLowering::Device,
        ..crate::lower::MirLoweringOptions::default()
    };
    let err = try_lower_source_to_mir(device_source, options)
        .expect_err("unresolved compatible point-membership store must refuse device lowering");
    assert!(
        err.iter().any(|e| {
            e.message
                .contains("device runtime checked point destination membership")
                && e.issue.ends_with("_not_yet")
        }),
        "expected MirError::not_yet for device runtime checked point destination membership, got: {err:?}"
    );
}

#[test]
fn relation_points_roundtrip_all_64_against_curried_oracle_via_clif_jit() {
    let source = r#"
space Bit { axis bool value ∈ [false, true] }
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right
space Curried = Left → (Right → Bit)

fn demo() → signed {
    if Rel.length() ≢ 64 { return 1 }
    if Rel.capacity() ≢ 64 { return 2 }
    if Curried.length() ≢ 64 { return 3 }
    for range 0 ‥ 64 let k {
        let point<Rel> r ← Rel[k]
        let point<Rel> r_copy ← Rel[k]
        let point<Curried> c ← Curried[k]
        if Rel.ordinal(r) ≢ k { return 4 }
        if r.ordinal() ≢ k { return 5 }
        if r_copy.ordinal() ≢ k { return 12 }
        if ¬(r ≡ r_copy) { return 6 }
        if r ≢ r_copy { return 7 }
        if k ≻ 0 {
            let point<Rel> prev ← Rel[k - 1]
            if ¬(r ≢ prev) { return 8 }
            if r ≡ prev { return 9 }
        }
        for range 0 ‥ 3 let i {
            let point<Left> a ← Left[i]
            let point<Right → Bit> row ← c(a)
            for range 0 ‥ 2 let j {
                let point<Right> b ← Right[j]
                let bool expected ← row(b).value
                if r(a, b) ≢ expected { return 100 + k }
                if Rel[k](a, b) ≢ expected { return 200 + k }
            }
        }
    }
    return 0
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn relation_points_empty_self_filtered_and_wide_execute_via_clif_jit() {
    let source = r#"
space Empty { axis unsigned e ∈ 0 ‥ 0 }
space Tag { axis unsigned code ∈ 0 ‥ 3 }
space Big { axis size x ∈ 0 ‥ 5000 }
space HugeMap = Big → Tag
space LeftEmpty = Empty ↔ HugeMap
space RightEmpty = HugeMap ↔ Empty
space EmptyBoth = Empty ↔ Empty

space Node { axis unsigned id ∈ [0, 2, 5] }
space SelfRel = Node ↔ Node

space Left { axis unsigned i ∈ 0 ‥ 3 }
space Filtered = Left { without i ≡ 1 }
space FilteredSelf = Filtered ↔ Filtered
space InlineFilteredSelf = Left { without i ≡ 1 } ↔ Left { without i ≡ 1 }

space Worker {
    axis unsigned team ∈ exclusive 4
    axis unsigned slot ∈ exclusive 8
}
space WorkerRel = Worker ↔ Worker

fn pow2(unsigned n) → inf {
    mut inf acc ← 1
    for range 0 ‥ n {
        acc ← acc * 2
    }
    return acc
}

fn bit_at(signed value, signed shift) → bool {
    mut signed rem ← value
    for range 0 ‥ shift {
        rem ← rem / 2
    }
    return (rem % 2) ≡ 1
}

fn demo() → signed {
    # Empty sides: single relation, ordinal 0, even opposite unmaterializable domains.
    if LeftEmpty.length() ≢ 1 { return 1 }
    if RightEmpty.length() ≢ 1 { return 2 }
    if EmptyBoth.length() ≢ 1 { return 3 }
    let point<LeftEmpty> le ← LeftEmpty[0]
    let point<RightEmpty> re ← RightEmpty[0]
    if le.ordinal() ≢ 0 { return 4 }
    if LeftEmpty.ordinal(le) ≢ 0 { return 5 }
    if re.ordinal() ≢ 0 { return 6 }
    if ¬(le ≡ LeftEmpty[0]) { return 7 }

    # Asymmetric self-relation (duplicate axis name `id`), including present zero (0, 0).
    if SelfRel.length() ≢ 512 { return 8 }
    let point<Node> n0 ← Node[0]
    let point<Node> n1 ← Node[1]
    if n0.id ≢ 0 { return 9 }
    let point<SelfRel> r_00 ← SelfRel[256]
    let point<SelfRel> r_01 ← SelfRel[128]
    let point<SelfRel> r_10 ← SelfRel[32]
    let point<SelfRel> r_empty ← SelfRel[0]
    if r_00.ordinal() ≢ 256 { return 10 }
    if ¬r_00(n0, n0) { return 11 }
    if r_empty(n0, n0) { return 12 }
    if ¬r_01(n0, n1) { return 13 }
    if r_01(n1, n0) { return 14 }
    if ¬r_10(n1, n0) { return 15 }
    if r_10(n0, n1) { return 16 }
    if ¬(r_01 ≢ r_10) { return 17 }

    # Filtered endpoints (named and inline) use compact admitted ordinals.
    if FilteredSelf.length() ≢ 16 { return 18 }
    if InlineFilteredSelf.length() ≢ 16 { return 19 }
    for range 0 ‥ 16 let k {
        let point<FilteredSelf> rf ← FilteredSelf[k]
        let point<InlineFilteredSelf> ri ← InlineFilteredSelf[k]
        if rf.ordinal() ≢ k { return 20 }
        if ri.ordinal() ≢ k { return 21 }
        for range 0 ‥ 2 let i {
            for range 0 ‥ 2 let j {
                let bool bit ← bit_at(k, 3 - (i * 2 + j))
                if rf(Filtered[i], Filtered[j]) ≢ bit { return 22 }
                if ri(Filtered[i], Filtered[j]) ≢ bit { return 23 }
            }
        }
    }

    # Wide ordinals (Worker ↔ Worker, 1024 pairs) & value equality independent of storage address.
    let inf hi_a ← pow2(1023) + 1
    let inf hi_b ← pow2(1023) + 1
    let point<WorkerRel> wa ← WorkerRel[hi_a]
    let point<WorkerRel> wb ← WorkerRel[hi_b]
    let point<WorkerRel> wc ← WorkerRel[hi_a - 1]
    if wa.ordinal() ≢ hi_a { return 24 }
    if wb.ordinal() ≢ hi_b { return 25 }
    if ¬(wa ≡ wb) { return 26 }
    if wa ≢ wb { return 27 }
    if ¬(wa ≢ wc) { return 28 }
    if ¬wa(Worker[0], Worker[0]) { return 29 }
    if wa(Worker[0], Worker[1]) { return 30 }
    if wa(Worker[31], Worker[30]) { return 31 }
    if ¬wa(Worker[31], Worker[31]) { return 32 }

    # Small legal query on the wide relation works without expanding 2^1024.
    let point<WorkerRel> small ← WorkerRel[1]
    if small.ordinal() ≢ 1 { return 33 }
    if small(Worker[0], Worker[0]) { return 34 }
    if ¬small(Worker[31], Worker[31]) { return 35 }
    return 0
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn relation_points_reject_past_end_and_device_lowering() {
    let source = r#"
space Empty { axis unsigned e ∈ 0 ‥ 0 }
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right
space EmptyRel = Empty ↔ Right

fn small_ok() {
    let point<Rel> r ← Rel[38]
    assert r.ordinal() ≡ 38
}

fn past_end_rel() {
    let point<Rel> _r ← Rel[64]
}

fn negative_rel() {
    let point<Rel> _r ← Rel[-1]
}

fn past_end_empty() {
    let point<EmptyRel> _r ← EmptyRel[1]
}

fn negative_empty() {
    let point<EmptyRel> _r ← EmptyRel[-1]
}
"#;
    let lowered = lower_source_to_mir(source);
    let small = find_mir_function(&lowered, "small_ok");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, small.id);
    assert!(stdout.is_empty());
    for name in ["past_end_rel", "negative_rel", "past_end_empty", "negative_empty"] {
        let func = find_mir_function(&lowered, name);
        let outcome =
            crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, func.id);
        assert!(outcome.is_err(), "{name} must trap at runtime");
    }

    // Device lowering explicitly refuses live relation lookup, inversion, and application.
    let device_lookup = r#"
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right
kernel k() → u64 {
    return Rel[0].ordinal()
}
"#;
    let options = crate::lower::MirLoweringOptions {
        kernel_lowering: crate::lower::KernelLowering::Device,
        ..crate::lower::MirLoweringOptions::default()
    };
    let err =
        try_lower_source_to_mir(device_lookup, options).expect_err("device relation lookup/ordinal must be refused");
    assert!(
        err.iter()
            .any(|e| e.message.contains("device relation point ordinal") && e.issue.ends_with("_not_yet")),
        "expected MirError::not_yet for device relation point ordinal, got: {err:?}"
    );
    let device_apply = r#"
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right
kernel k(point<Rel> r, point<Left> a, point<Right> b) → u64 {
    return when r(a, b) then 1 else 0
}
"#;
    let options = crate::lower::MirLoweringOptions {
        kernel_lowering: crate::lower::KernelLowering::Device,
        ..crate::lower::MirLoweringOptions::default()
    };
    let err = try_lower_source_to_mir(device_apply, options).expect_err("device relation application must be refused");
    assert!(
        err.iter()
            .any(|e| e.message.contains("device relation application") && e.issue.ends_with("_not_yet")),
        "expected MirError::not_yet for device relation application, got: {err:?}"
    );
}

#[test]
fn relation_converse_and_pointwise_ops_execute_via_clif_jit() {
    let source = r#"
space Empty { axis unsigned e ∈ 0 ‥ 0 }
space One { axis unsigned z ∈ 0 ‥ 1 }
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right
space Rev = Right ↔ Left
space Row = One ↔ Left
space Col = Left ↔ One
space Node { axis unsigned id ∈ [0, 2, 5] }
space SelfRel = Node ↔ Node
space Big { axis size x ∈ 0 ‥ 5000 }
space HugeMap = Big → Left
space LeftEmpty = Empty ↔ HugeMap
space RightEmpty = HugeMap ↔ Empty
space Filtered = Left { without i ≡ 1 }
space FilteredSelf = Filtered ↔ Filtered
space InlineFilteredSelf = Left { without i ≡ 1 } ↔ Left { without i ≡ 1 }
space Worker {
    axis unsigned team ∈ exclusive 4
    axis unsigned slot ∈ exclusive 8
}
space WorkerRel = Worker ↔ Worker

fn pow2(unsigned n) → inf {
    mut inf acc ← 1
    for range 0 ‥ n {
        acc ← acc * 2
    }
    return acc
}

fn demo() → signed {
    # All 64 non-square 3x2 relations: converse pair membership, involution, and example 5 oracle.
    if Rel[38].converse().ordinal() ≢ 42 { return 1 }
    if Rev[42].converse().ordinal() ≢ 38 { return 2 }
    for range 0 ‥ 64 let k {
        let point<Rel> r ← Rel[k]
        let point<Rev> rt ← r.converse()
        let point<Rel> back ← rt.converse()
        if back.ordinal() ≢ k { return 3 }
        if back ≢ r { return 4 }
        for range 0 ‥ 3 let i {
            let point<Left> a ← Left[i]
            for range 0 ‥ 2 let j {
                let point<Right> b ← Right[j]
                if rt(b, a) ≢ r(a, b) { return 5 }
                if back(a, b) ≢ r(a, b) { return 6 }
            }
        }
    }

    # Single-row / single-column 1x3 <-> 3x1 fast path.
    for range 0 ‥ 8 let k {
        let point<Row> r ← Row[k]
        let point<Col> rt ← r.converse()
        if rt.converse().ordinal() ≢ k { return 7 }
        for range 0 ‥ 3 let i {
            if rt(Left[i], One[0]) ≢ r(One[0], Left[i]) { return 8 }
        }
    }

    # Asymmetric self-relation including present zero (0, 0).
    let point<Node> n0 ← Node[0]
    let point<Node> n1 ← Node[1]
    let point<SelfRel> r_00 ← SelfRel[256]
    let point<SelfRel> r_01 ← SelfRel[128]
    let point<SelfRel> r_10 ← SelfRel[32]
    if r_00.converse().ordinal() ≢ 256 { return 9 }
    if r_01.converse().ordinal() ≢ 32 { return 10 }
    if r_10.converse().ordinal() ≢ 128 { return 11 }
    if r_01.converse() ≢ r_10 { return 12 }
    if ¬r_01.converse()(n1, n0) { return 13 }
    if r_01.converse()(n0, n1) { return 14 }
    if r_00.union(r_01).intersection(r_00).ordinal() ≢ 256 { return 15 }
    if r_00.union(r_01).difference(r_00).ordinal() ≢ 128 { return 16 }

    # Empty endpoints: unique empty relation ordinal 0.
    let point<LeftEmpty> le ← LeftEmpty[0]
    let point<RightEmpty> re ← RightEmpty[0]
    if le.converse().ordinal() ≢ 0 { return 17 }
    if re.converse().ordinal() ≢ 0 { return 18 }
    if le.union(le).ordinal() ≢ 0 { return 19 }
    if le.intersection(le).ordinal() ≢ 0 { return 20 }
    if le.difference(le).ordinal() ≢ 0 { return 21 }

    # Pointwise Boolean operations and algebraic identities on 3x2.
    let point<Rel> empty ← Rel[0]
    let point<Rel> full ← Rel[63]
    for range 0 ‥ 64 let a {
        let point<Rel> ra ← Rel[a]
        if ra.union(ra) ≢ ra { return 22 }
        if ra.intersection(ra) ≢ ra { return 23 }
        if ra.difference(ra) ≢ empty { return 24 }
        if ra.union(empty) ≢ ra { return 25 }
        if ra.intersection(empty) ≢ empty { return 26 }
        if ra.union(full) ≢ full { return 27 }
        if ra.intersection(full) ≢ ra { return 28 }
        if empty.difference(ra) ≢ empty { return 29 }
    }
    let point<Rel> s1 ← Rel[38]
    let point<Rel> s2 ← Rel[27]
    let point<Rel> u ← s1.union(s2)
    let point<Rel> inter ← s1.intersection(s2)
    let point<Rel> diff ← s1.difference(s2)
    for range 0 ‥ 3 let i {
        let point<Left> a ← Left[i]
        for range 0 ‥ 2 let j {
            let point<Right> b ← Right[j]
            if u(a, b) ≢ (s1(a, b) or s2(a, b)) { return 30 }
            if inter(a, b) ≢ (s1(a, b) and s2(a, b)) { return 31 }
            if diff(a, b) ≢ (s1(a, b) and ¬s2(a, b)) { return 32 }
        }
    }
    if u ≢ s2.union(s1) { return 33 }
    if inter ≢ s2.intersection(s1) { return 34 }
    if s1.union(inter) ≢ s1 { return 35 }
    if s1.intersection(u) ≢ s1 { return 36 }
    if full.difference(u) ≢ full.difference(s1).intersection(full.difference(s2)) { return 37 }
    if full.difference(inter) ≢ full.difference(s1).union(full.difference(s2)) { return 38 }

    # Filtered equivalent endpoints share compact admitted ordering.
    let point<FilteredSelf> fa ← FilteredSelf[10]
    let point<InlineFilteredSelf> fb ← InlineFilteredSelf[6]
    if fa.union(fb).ordinal() ≢ 14 { return 39 }
    if fa.intersection(fb).ordinal() ≢ 2 { return 40 }
    if fa.difference(fb).ordinal() ≢ 8 { return 41 }

    # Wide 1024-bit Worker ↔ Worker operations without expanding 2^1024.
    let inf msb ← pow2(1023)
    let inf bit_0_1 ← pow2(1022)
    let inf bit_1_0 ← pow2(991)
    let point<WorkerRel> w01 ← WorkerRel[bit_0_1]
    let point<WorkerRel> w10 ← WorkerRel[bit_1_0]
    let point<WorkerRel> w_hi ← WorkerRel[msb]
    let point<WorkerRel> w_lo ← WorkerRel[1]
    if w01.converse().ordinal() ≢ bit_1_0 { return 42 }
    if w10.converse().ordinal() ≢ bit_0_1 { return 43 }
    if w_hi.union(w_lo).ordinal() ≢ (msb + 1) { return 44 }
    if w_hi.union(w_lo).intersection(w_lo).ordinal() ≢ 1 { return 45 }
    if w_hi.union(w_lo).difference(w_hi).ordinal() ≢ 1 { return 46 }
    return 0
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());

    let latin = r#"
spatium Sinister { axis magnitudo i ∈ 0 ‥ 3 }
spatium Dexter { axis magnitudo j ∈ 0 ‥ 2 }
spatium Rel = Sinister ↔ Dexter
spatium Rev = Dexter ↔ Sinister

functio demo() → signatus {
    sit punctum<Rel> a ← Rel[38]
    sit punctum<Rel> b ← Rel[27]
    sit punctum<Rev> rt ← a.conversa()
    si rt.ordinalis() ≢ 42 { redde 1 }
    si a.unio(b).ordinalis() ≢ 63 { redde 2 }
    si a.intersectio(b).ordinalis() ≢ 2 { redde 3 }
    si a.differentia(b).ordinalis() ≢ 36 { redde 4 }
    redde 0
}
"#;
    let latin_pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("la locale pack");
    let mut parsed_la = radix_parser::parse(radix_lexer::lex_with_locale_pack(latin, &latin_pack));
    assert!(parsed_la.errors.is_empty(), "parse failed: {:?}", parsed_la.errors);
    let program_la = parsed_la.program.as_ref().expect("parsed program");
    let mut config_la = PassConfig::for_target(Target::MirClif);
    config_la.locale_pack = Some(latin_pack);
    let analysis_la = radix_semantic::analyze(program_la, &config_la, &mut parsed_la.interner);
    assert!(analysis_la.success(), "semantic analysis failed: {:?}", analysis_la.diagnostics);
    let analysis_la_box = Box::leak(Box::new(analysis_la));
    let interner_la_box = Box::leak(Box::new(parsed_la.interner));
    let view_la = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir: analysis_la_box.hir.as_ref().expect("analyzed HIR"),
        types: &analysis_la_box.types,
        shape_obligations: &analysis_la_box.shape_obligations,
        kernel_requirements: &analysis_la_box.kernel_requirements,
        kernel_eligibility: &analysis_la_box.kernel_eligibility,
        tensor_edge_policies: &analysis_la_box.tensor_edge_policies,
        resolver: &analysis_la_box.resolver,
        annotation_contracts: &analysis_la_box.annotation_contracts,
        libraries: Box::leak(Box::new(LibraryRegistry::default())),
        function_facts: Box::leak(Box::new(FunctionFactTable::default())),
        resolved_uses: Box::leak(Box::new(ResolvedUseIndex::default())),
        qualified_identities: Box::leak(Box::new(QualifiedIdentityTable::default())),
        package_import_identities: None,
        provenance: Box::leak(Box::new(FunctionProvenanceTable::default())),
        radix_lanes: &analysis_la_box.radix_lanes,
        gpu_builtins: &analysis_la_box.gpu_builtins,
        cli_program: None,
        display_tokens: Box::leak(Box::new(DisplayTokens::latin())),
        interner: interner_la_box,
    };
    let lowered_la = crate::lower::lower_analyzed_unit(view_la, crate::lower::MirLoweringOptions::default())
        .expect("Latin MIR lowering");
    let demo_la = find_mir_function(&lowered_la, "demo");
    let stdout_la =
        crate::clif_jit_test::run_clif_jit_function(&lowered_la.validated, &lowered_la.interner, demo_la.id);
    assert!(stdout_la.is_empty());

    // Device lowering explicitly refuses converse and pointwise operations.
    let device_converse = r#"
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right
space Rev = Right ↔ Left
kernel k(point<Rel> r) → u64 {
    let point<Rev> _rt ← r.converse()
    return 0
}
"#;
    let options = crate::lower::MirLoweringOptions {
        kernel_lowering: crate::lower::KernelLowering::Device,
        ..crate::lower::MirLoweringOptions::default()
    };
    let err = try_lower_source_to_mir(device_converse, options).expect_err("device relation converse must be refused");
    assert!(
        err.iter()
            .any(|e| e.message.contains("device relation converse") && e.issue.ends_with("_not_yet")),
        "expected MirError::not_yet for device relation converse, got: {err:?}"
    );
    let device_union = r#"
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right
kernel k(point<Rel> a, point<Rel> b) → u64 {
    let point<Rel> _u ← a.union(b)
    return 0
}
"#;
    let options = crate::lower::MirLoweringOptions {
        kernel_lowering: crate::lower::KernelLowering::Device,
        ..crate::lower::MirLoweringOptions::default()
    };
    let err = try_lower_source_to_mir(device_union, options)
        .expect_err("device relation pointwise operation must be refused");
    assert!(
        err.iter()
            .any(|e| e.message.contains("device relation pointwise operation") && e.issue.ends_with("_not_yet")),
        "expected MirError::not_yet for device relation pointwise operation, got: {err:?}"
    );
}

#[test]
fn compact_scalar_field_read_write_and_view_lower_to_mir() {
    let source = r#"
space Worker { axis u32 id ∈ [10, 20, 30] without id ≡ 20 }
space Empty { axis u32 id ∈ [1, 2] without id ≻ 0 }
fn demo(mut tensor<f32, [2]> buf, point<Worker> p, f32 v) → f32 {
    do {
        mut field<Worker, f32> wf ← buf ↦ field<Worker, f32>
        wf[p] ← v
        return wf[p]
    } catch err {
        return 0.0
    }
}
fn empty_view(tensor<f32, [0]> buf) → bool {
    do {
        let field<Empty, f32> ef ← buf ↦ field<Empty, f32>
        return true
    } catch err {
        return false
    }
}
"#;
    let unit = lower_source_to_mir(source);
    let demo = find_mir_function(&unit, "demo");
    let has_convert = unit.validated.program().functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, MirIntrinsic::Convert(_))
                )
            })
        })
    });
    let has_try_call = demo
        .blocks
        .iter()
        .any(|b| matches!(&b.terminator.kind, MirTerminatorKind::TryCall { .. }));
    let has_get = demo.blocks.iter().any(|b| {
        b.statements.iter().any(|s| {
            matches!(
                &s.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorGet)
            )
        })
    });
    let has_set = demo.blocks.iter().any(|b| {
        b.statements.iter().any(|s| {
            matches!(
                &s.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorSet)
            )
        })
    });
    assert!(has_convert, "expected validated compact field view conversion");
    assert!(
        has_try_call,
        "expected TryCall routing for checked compact field view inside catch"
    );
    assert!(has_get, "expected TensorGet for compact field read");
    assert!(has_set, "expected TensorSet for compact field write");
}

#[test]
fn masked_field_observation_bridge_lowers_with_source_positions_and_eval_order() {
    let source = r#"
space Worker { axis u32 id ∈ [10, 20, 30] without id ≡ 20 }
space Senior = Worker { without id ≡ 10 }
fn recv(field<Worker, signed, via masked> op) → field<Worker, signed, via masked> { return op }
fn recv_mut(mut field<Worker, signed, via masked> op) → mut field<Worker, signed, via masked> { return op }
fn key_fn(point<Worker> p) → point<Worker> { return p }
fn rhs_fn(signed v) → signed { return v }
fn roundtrip(record<values: tensor<signed, [3]>, valid: tensor<bool, [3]>> obs) → record<values: tensor<signed, [3]>, valid: tensor<bool, [3]>> {
    do {
        let field<Worker, signed, via masked> mf ← obs ↦ field<Worker, signed, via masked>
        return mf ↦ record<values: tensor<signed, [3]>, valid: tensor<bool, [3]>>
    } catch err {
        return obs
    }
}
fn read_order(field<Worker, signed, via masked> op, point<Worker> p) → signed {
    return recv(op)[key_fn(p)]
}
fn write_order(mut field<Worker, signed, via masked> op, point<Worker> p, signed v) {
    recv_mut(mut op)[key_fn(p)] ← rhs_fn(v)
}
"#;
    let unit = lower_source_to_mir(source);
    let rt = find_mir_function(&unit, "roundtrip");
    let has_convert = unit.validated.program().functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, MirIntrinsic::Convert(_))
                )
            })
        })
    });
    let has_try_call = rt
        .blocks
        .iter()
        .any(|b| matches!(&b.terminator.kind, MirTerminatorKind::TryCall { .. }));
    assert!(has_convert, "expected explicit masked field conversion in MIR");
    assert!(
        has_try_call,
        "expected TryCall routing for checked masked field view inside catch"
    );

    let call_names = |func_name: &str| -> Vec<String> {
        let func = find_mir_function(&unit, func_name);
        let mut names = Vec::new();
        let mut record_callee = |callee: &MirCallee| {
            let target = match callee {
                MirCallee::Function(id) => unit
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|f| f.id == *id),
                MirCallee::Definition { source, .. } => unit
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|f| f.source == Some(*source)),
                _ => None,
            };
            if let Some(sym) = target.and_then(|f| f.name) {
                names.push(unit.interner.resolve(sym).to_owned());
            }
        };
        let mut queue = std::collections::VecDeque::new();
        if let Some(entry) = func.blocks.first() {
            queue.push_back(entry.id);
        }
        let mut visited = std::collections::BTreeSet::new();
        while let Some(block_id) = queue.pop_front() {
            if !visited.insert(block_id) {
                continue;
            }
            let Some(block) = func.blocks.iter().find(|b| b.id == block_id) else {
                continue;
            };
            for stmt in &block.statements {
                if let MirStatementKind::Call { callee, .. } = &stmt.kind {
                    record_callee(callee);
                }
            }
            match &block.terminator.kind {
                MirTerminatorKind::TryCall { callee, ok_block, .. } => {
                    record_callee(callee);
                    queue.push_back(*ok_block);
                }
                MirTerminatorKind::Goto(next) => queue.push_back(*next),
                MirTerminatorKind::Branch { then_block, else_block, .. } => {
                    queue.push_back(*then_block);
                    queue.push_back(*else_block);
                }
                _ => {}
            }
        }
        names
    };
    assert_eq!(call_names("read_order"), vec!["recv", "key_fn"]);
    assert_eq!(call_names("write_order"), vec!["recv_mut", "key_fn", "rhs_fn"]);
}

#[test]
fn masked_field_subset_key_uses_parent_source_position() {
    let source = r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
space Senior = Worker { without id ≡ 20 }
fn read_parent(field<Worker, signed, via masked> op) → signed {
    let point<Senior> s ← Senior[1]
    return op[s]
}
"#;
    let unit = lower_source_to_mir(source);
    let func = find_mir_function(&unit, "read_parent");
    let has_parent_position_2 = func.blocks.iter().any(|b| {
        b.statements.iter().any(|s| {
            matches!(
                &s.kind,
                MirStatementKind::Construct { aggregate, .. }
                    if aggregate.kind == MirAggregateKind::Array
                        && matches!(
                            &aggregate.fields,
                            MirAggregateFields::Ordered(items)
                                if matches!(
                                    items.as_slice(),
                                    [MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2)))]
                                )
                        )
            )
        })
    });
    assert!(
        has_parent_position_2,
        "expected Senior[1] (id=30) to translate to parent masked source position [2], not local [1]"
    );
}

#[test]
fn device_masked_field_access_stays_refused_before_device_lowering() {
    let source = r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
@ kernel
fn read_device(field<Worker, f32, via masked> op, point<Worker> p) → f32 {
    return op[p]
}
"#;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(
        !analysis.success(),
        "device kernel with masked field parameter must stay refused until #4458-#4460"
    );
    assert!(
        analysis
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::KernelExtentUnproven)),
        "expected KernelExtentUnproven refusal, got: {:?}",
        analysis.diagnostics
    );
}

#[test]
fn device_compact_field_access_stays_refused_before_device_lowering() {
    let source = r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
@ kernel
fn read_device(field<Worker, f32> op, point<Worker> p) → f32 {
    return op[p]
}
"#;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(
        !analysis.success(),
        "device kernel with field parameter must stay refused until #4458-#4460"
    );
    assert!(
        analysis
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::KernelExtentUnproven)),
        "expected KernelExtentUnproven refusal, got: {:?}",
        analysis.diagnostics
    );
}

#[test]
fn compact_field_subset_key_uses_parent_domain_ordinal() {
    let source = r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
space Senior = Worker { without id ≡ 20 }
fn read_parent(field<Worker, f32> op) → f32 {
    let point<Senior> s ← Senior[1]
    return op[s]
}
"#;
    let unit = lower_source_to_mir(source);
    let func = find_mir_function(&unit, "read_parent");
    let has_parent_ordinal_2 = func.blocks.iter().any(|b| {
        b.statements.iter().any(|s| {
            matches!(
                &s.kind,
                MirStatementKind::Construct { aggregate, .. }
                    if aggregate.kind == MirAggregateKind::Array
                        && matches!(
                            &aggregate.fields,
                            MirAggregateFields::Ordered(items)
                                if matches!(
                                    items.as_slice(),
                                    [MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2)))]
                                )
                        )
            )
        })
    });
    assert!(
        has_parent_ordinal_2,
        "expected Senior[1] (id=30) to translate to parent compact ordinal 2, not local ordinal 1"
    );
}

#[test]
fn compact_scalar_field_evaluates_receiver_before_key_and_rhs() {
    let source = r#"
space Worker { axis u32 id ∈ [10, 20, 30] without id ≡ 20 }
fn recv(field<Worker, f32> op) → field<Worker, f32> { return op }
fn recv_mut(mut field<Worker, f32> op) → mut field<Worker, f32> { return op }
fn key_fn(point<Worker> p) → point<Worker> { return p }
fn rhs_fn(f32 v) → f32 { return v }
fn read_order(field<Worker, f32> op, point<Worker> p) → f32 {
    return recv(op)[key_fn(p)]
}
fn write_order(mut field<Worker, f32> op, point<Worker> p, f32 v) {
    recv_mut(mut op)[key_fn(p)] ← rhs_fn(v)
}
"#;
    let unit = lower_source_to_mir(source);
    let call_names = |func_name: &str| -> Vec<String> {
        let func = find_mir_function(&unit, func_name);
        let mut names = Vec::new();
        let mut record_callee = |callee: &MirCallee| {
            let target = match callee {
                MirCallee::Function(id) => unit
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|f| f.id == *id),
                MirCallee::Definition { source, .. } => unit
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|f| f.source == Some(*source)),
                _ => None,
            };
            if let Some(sym) = target.and_then(|f| f.name) {
                names.push(unit.interner.resolve(sym).to_owned());
            }
        };
        let mut queue = std::collections::VecDeque::new();
        if let Some(entry) = func.blocks.first() {
            queue.push_back(entry.id);
        }
        let mut visited = std::collections::BTreeSet::new();
        while let Some(block_id) = queue.pop_front() {
            if !visited.insert(block_id) {
                continue;
            }
            let Some(block) = func.blocks.iter().find(|b| b.id == block_id) else {
                continue;
            };
            for stmt in &block.statements {
                if let MirStatementKind::Call { callee, .. } = &stmt.kind {
                    record_callee(callee);
                }
            }
            match &block.terminator.kind {
                MirTerminatorKind::TryCall { callee, ok_block, .. } => {
                    record_callee(callee);
                    queue.push_back(*ok_block);
                }
                MirTerminatorKind::Goto(next) => queue.push_back(*next),
                MirTerminatorKind::Branch { then_block, else_block, .. } => {
                    queue.push_back(*then_block);
                    queue.push_back(*else_block);
                }
                _ => {}
            }
        }
        names
    };
    assert_eq!(call_names("read_order"), vec!["recv", "key_fn"]);
    assert_eq!(call_names("write_order"), vec!["recv_mut", "key_fn", "rhs_fn"]);
}

#[test]
fn generic_space_and_point_queries_fail_closed_at_mir_lowering_without_placeholder() {
    let cases = [
        (
            "space_length",
            r#"
space Team { axis unsigned id ∈ [10, 20, 30] }
fn space_len<space S>() → inf { return S.length() }
fn call() → inf { return space_len<Team>() }
"#,
        ),
        (
            "space_ordinal",
            r#"
space Team { axis unsigned id ∈ [10, 20, 30] }
fn space_ord<space S>(point<S> p) → inf { return S.ordinal(p) }
fn call(point<Team> t) → inf { return space_ord<Team>(t) }
"#,
        ),
        (
            "point_ordinal",
            r#"
space Team { axis unsigned id ∈ [10, 20, 30] }
fn point_ord<point P>(P p) → inf { return p.ordinal() }
fn call(point<Team> t) → inf { return point_ord<point<Team>>(t) }
"#,
        ),
    ];

    for (label, source) in cases {
        let err = try_lower_source_to_mir(source, crate::lower::MirLoweringOptions::default()).expect_err(&format!(
            "{label}: unspecialized generic space/point query must fail closed at MIR lowering"
        ));
        assert!(!err.is_empty(), "{label}: expected explicit MIR lowering refusal");
    }
}

#[test]
fn relation_composition_matches_oracle_on_host_clif_jit() {
    let source = r#"
space A { axis unsigned i ∈ 0 ‥ 3 }
space B { axis unsigned j ∈ 0 ‥ 2 }
space C { axis unsigned k ∈ 0 ‥ 4 }
space Empty { axis unsigned e ∈ 0 ‥ 0 }

space AB = A ↔ B
space BC = B ↔ C
space AC = A ↔ C
space AA = A ↔ A
space BB = B ↔ B

space AEmpty = A ↔ Empty
space EmptyC = Empty ↔ C
space EmptyB = Empty ↔ B
space BEmpty = B ↔ Empty

# Filtered endpoints with holes (admitted coordinates exclude 1 / 2).
space ARaw { axis unsigned id ∈ [0, 1, 2, 5] }
space BRaw { axis unsigned code ∈ [0, 2, 4] }
space CRaw { axis unsigned slot ∈ [0, 1, 3, 5, 7] }
space AF = ARaw { without id ≡ 1 }
space BF = BRaw { without code ≡ 2 }
space CF = CRaw { without slot ≡ 1 }
space ABF = AF ↔ BF
space BCF = BF ↔ CF
space ACF = AF ↔ CF

fn bit_at(inf value, inf pos) → bool {
    mut inf rem ← value
    mut inf steps ← 0
    for range 0 ‥ pos let step {
        steps ← step
        rem ← rem / 2
    }
    return steps ≽ 0 and (rem % 2) ≡ 1
}

fn oracle_has_witness(inf r_ord, inf s_ord, inf i, inf l, inf m, inf k, inf n) → bool {
    for range 0 ‥ k let j {
        let inf r_pos ← (m * k) - 1 - (i * k + j)
        let inf s_pos ← (k * n) - 1 - (j * n + l)
        if bit_at(r_ord, r_pos) and bit_at(s_ord, s_pos) {
            return true
        }
    }
    return false
}

# Independent triple-loop Boolean witness oracle for (m × k) ; (k × n).
fn oracle_compose(inf r_ord, inf s_ord, inf m, inf k, inf n) → inf {
    mut inf out ← 0
    for range 0 ‥ m let i {
        for range 0 ‥ n let l {
            out ← out * 2
            if oracle_has_witness(r_ord, s_ord, i, l, m, k, n) {
                out ← out + 1
            }
        }
    }
    return out
}

fn check_pair(inf r_ord, inf s_ord) → signed {
    let point<AB> r ← AB[r_ord]
    let point<BC> s ← BC[s_ord]
    let point<AC> got ← r.compose(s)
    let inf expected ← oracle_compose(r_ord, s_ord, 3, 2, 4)
    if got.ordinal() ≢ expected { return 1 }
    if AC.ordinal(got) ≢ expected { return 2 }
    for range 0 ‥ 3 let i {
        for range 0 ‥ 4 let l {
            let inf bit_pos ← 11 - (i * 4 + l)
            let bool exp_bit ← bit_at(expected, bit_pos)
            if got(A[i], C[l]) ≢ exp_bit { return 3 }
        }
    }
    return 0
}

fn demo() → signed {
    # 1. No witnesses: empty inputs and disjoint middle support.
    if check_pair(0, 0) ≢ 0 { return 10 }
    if check_pair(0, 255) ≢ 0 { return 11 }
    if check_pair(63, 0) ≢ 0 { return 12 }
    # r uses only b0 (rows 10, 10, 10 => 42); s uses only b1 (row1 = 1111 => 15).
    if check_pair(42, 15) ≢ 0 { return 13 }

    # 2. Multiple witnesses: idempotent Boolean OR (NOT integer count!).
    if check_pair(63, 255) ≢ 0 { return 20 }
    # r connects a0 to both b0 & b1 (110000 = 48); s connects both b0 & b1 to c0 (10001000 = 136).
    let point<AC> multi ← AB[48].compose(BC[136])
    if multi.ordinal() ≢ 2048 { return 21 }
    if ¬multi(A[0], C[0]) { return 22 }
    if multi(A[0], C[1]) { return 23 }

    # 3. Varied 3×2 by 2×4 inputs checked against independent triple-loop oracle.
    if check_pair(38, 173) ≢ 0 { return 30 }
    if check_pair(21, 90) ≢ 0 { return 31 }
    if check_pair(1, 1) ≢ 0 { return 32 }
    if check_pair(32, 128) ≢ 0 { return 33 }
    if check_pair(19, 203) ≢ 0 { return 34 }
    if check_pair(53, 71) ≢ 0 { return 35 }
    if check_pair(10, 102) ≢ 0 { return 36 }
    if check_pair(45, 195) ≢ 0 { return 37 }
    if check_pair(38, 240) ≢ 0 { return 38 }
    if check_pair(38, 15) ≢ 0 { return 39 }

    # 4. Zero-length middle domain and zero-length outer domains -> ordinal 0.
    let point<AC> zero_mid ← AEmpty[0].compose(EmptyC[0])
    if zero_mid.ordinal() ≢ 0 { return 40 }
    for range 0 ‥ 3 let i {
        for range 0 ‥ 4 let l {
            if zero_mid(A[i], C[l]) { return 41 }
        }
    }
    let point<EmptyC> zero_left ← EmptyB[0].compose(BC[173])
    if zero_left.ordinal() ≢ 0 { return 42 }
    let point<AEmpty> zero_right ← AB[38].compose(BEmpty[0])
    if zero_right.ordinal() ≢ 0 { return 43 }

    # 5. Filtered endpoints with holes + valid zero coordinate (id=0, code=0, slot=0).
    if AF.length() ≢ 3 { return 50 }
    if BF.length() ≢ 2 { return 51 }
    if CF.length() ≢ 4 { return 52 }
    let point<ABF> rf ← ABF[38]
    let point<BCF> sf ← BCF[173]
    let point<ACF> gf ← rf.compose(sf)
    let inf ef ← oracle_compose(38, 173, 3, 2, 4)
    if gf.ordinal() ≢ ef { return 53 }
    for range 0 ‥ 3 let i {
        for range 0 ‥ 4 let l {
            let bool exp_bit ← bit_at(ef, 11 - (i * 4 + l))
            if gf(AF[i], CF[l]) ≢ exp_bit { return 54 }
        }
    }
    # Present zero coordinate witness: (id=0, code=0) ; (code=0, slot=0) -> (id=0, slot=0).
    let point<ACF> zero_witness ← ABF[32].compose(BCF[128])
    if zero_witness.ordinal() ≢ 2048 { return 55 }
    if ¬zero_witness(AF[0], CF[0]) { return 56 }
    if AF[0].id ≢ 0 or BF[0].code ≢ 0 or CF[0].slot ≢ 0 { return 57 }

    # 6. Identity laws on 3×2: id_A = 100_010_001 = 273, id_B = 10_01 = 9.
    let point<AB> base ← AB[38]
    if AA[273].compose(base).ordinal() ≢ 38 { return 60 }
    if base.compose(BB[9]).ordinal() ≢ 38 { return 61 }

    # 7. Associativity on 2×2: (r ; s) ; u == r ; (s ; u).
    let point<BB> b1 ← BB[13]
    let point<BB> b2 ← BB[6]
    let point<BB> b3 ← BB[11]
    if b1.compose(b2).compose(b3) ≢ b1.compose(b2.compose(b3)) { return 70 }

    # 8. Ordinary reduction order stays unchanged (numeric matmul lowers separately).
    mut signed acc ← 0
    for range 1 ‥ 5 let v {
        acc ← acc * 10 + v
    }
    if acc ≢ 1234 { return 81 }

    return 0
}

fn matmul_unchanged(matrix<f64, [1, 3]> vx, matrix<f64, [3, 1]> vy) → matrix<f64, [1, 1]> ∴ vx ⋅ vy
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn relation_composition_refuses_device_and_over_budget() {
    let device_compose = r#"
space A { axis unsigned i ∈ 0 ‥ 3 }
space B { axis unsigned j ∈ 0 ‥ 2 }
space C { axis unsigned k ∈ 0 ‥ 4 }
space AB = A ↔ B
space BC = B ↔ C
kernel k(point<AB> r, point<BC> s, point<A> a, point<C> c) → u64 {
    let _ t ← r.compose(s)
    return when t(a, c) then 1 else 0
}
"#;
    let options = crate::lower::MirLoweringOptions {
        kernel_lowering: crate::lower::KernelLowering::Device,
        ..crate::lower::MirLoweringOptions::default()
    };
    let err = try_lower_source_to_mir(device_compose, options).expect_err("device relation compose must be refused");
    assert!(
        err.iter()
            .any(|e| e.message.contains("device relation composition") && e.issue.ends_with("_not_yet")),
        "expected MirError::not_yet for device relation composition, got: {err:?}"
    );

    let over_budget = r#"
space Big { axis unsigned i ∈ 0 ‥ 65 }
space Rel = Big ↔ Big
fn bad(point<Rel> r, point<Rel> s) → unsigned {
    return r.compose(s).ordinal()
}
"#;
    let err = try_lower_source_to_mir(over_budget, crate::lower::MirLoweringOptions::default())
        .expect_err("over-budget relation compose must be refused");
    assert!(
        err.iter().any(|e| {
            e.message
                .contains("relation composition exceeds host traversal budget")
                && e.issue.ends_with("_not_yet")
        }),
        "expected MirError::not_yet for over-budget relation composition, got: {err:?}"
    );
}

#[test]
fn field_lane_proof_carries_through_mir_lowering_for_filtered_subset() {
    let source = r#"
space Worker { axis u32 id ∈ [10, 20, 30, 40] }
space Senior = Worker { without id ≡ 20 }
fn update_senior(field<Worker, f32> prev, mut field<Worker, f32> dst) {
    for from Senior thread lane let p {
        dst[p] ← prev[p]
    }
}
fn run_update() {
    let tensor<f32, [4]> src_buf ← [10.0, 20.0, 30.0, 40.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [4]> dst_buf ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    do {
        let field<Worker, f32> prev ← src_buf ↦ field<Worker, f32>
        mut field<Worker, f32> dst ← dst_buf ↦ field<Worker, f32>
        update_senior(prev, mut dst)
        assert dst[Worker[0]] ≡ 10.0
        assert dst[Worker[1]] ≡ 2.0
        assert dst[Worker[2]] ≡ 30.0
        assert dst[Worker[3]] ≡ 40.0
    } catch err {
        assert false
    }
}
"#;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic failed: {:?}", analysis.diagnostics);
    assert_eq!(
        analysis.shape_obligations.field_lane_proofs.len(),
        2,
        "expected write + gather read field lane proofs: {:?}",
        analysis.shape_obligations.field_lane_proofs
    );
    let unit = lower_source_to_mir(source);
    let update_fn = find_mir_function(&unit, "update_senior");
    let has_get = update_fn.blocks.iter().any(|b| {
        b.statements.iter().any(|s| {
            matches!(
                &s.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorGet)
            )
        })
    });
    let has_set = update_fn.blocks.iter().any(|b| {
        b.statements.iter().any(|s| {
            matches!(
                &s.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorSet)
            )
        })
    });
    assert!(has_get, "expected TensorGet for field gather read in update_senior");
    assert!(has_set, "expected TensorSet for field write in update_senior");
    let run_fn = find_mir_function(&unit, "run_update");
    let calls_update = |callee: &MirCallee| match callee {
        MirCallee::Function(id) => *id == update_fn.id,
        MirCallee::Definition { source, .. } => Some(*source) == update_fn.source,
        _ => false,
    };
    assert!(
        run_fn.blocks.iter().any(|b| {
            b.statements
                .iter()
                .any(|s| matches!(&s.kind, MirStatementKind::Call { callee, .. } if calls_update(callee)))
                || matches!(
                    &b.terminator.kind,
                    MirTerminatorKind::TryCall { callee, .. } if calls_update(callee)
                )
        }),
        "expected run_update to call update_senior"
    );
}

#[test]
fn compact_mapping_point_field_lowers_checked_read_write_and_application() {
    let source = r#"
space Cell { axis u32 i ∈ exclusive 8 }
space Bit { axis u32 b ∈ exclusive 2 }
space Tri { axis u32 t ∈ exclusive 3 }
space Board = Cell → Bit
space TriMap = Tri → Tri
space Patch { axis u32 s ∈ exclusive 2 }

fn make_and_project(tensor<u8, [2]> buf, point<Patch> p, point<Cell> c) → point<Bit> {
    do {
        let field<Patch, point<Board>> boards ← buf ↦ field<Patch, point<Board>>
        return boards[p](c)
    } catch err {
        return Bit[0]
    }
}

fn write_board(mut field<Patch, point<Board>> boards, point<Patch> p, point<Board> b) {
    boards[p] ← b
}

fn read_tri(field<Patch, point<TriMap>> tris, point<Patch> p) → point<TriMap> {
    return tris[p]
}

fn write_tri(mut field<Patch, point<TriMap>> tris, point<Patch> p, point<TriMap> t) {
    tris[p] ← t
}
"#;
    let unit = lower_source_to_mir(source);
    let has_collection_op = |func_name: &str, op: MirCollectionOp| {
        find_mir_function(&unit, func_name).blocks.iter().any(|b| {
            b.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if call.intrinsic == MirIntrinsic::Collection(op)
                )
            })
        })
    };
    assert!(has_collection_op("make_and_project", MirCollectionOp::TensorGet));
    assert!(has_collection_op("write_board", MirCollectionOp::TensorSet));
    assert!(has_collection_op("read_tri", MirCollectionOp::TensorGet));
    assert!(has_collection_op("write_tri", MirCollectionOp::TensorSet));

    // Full u8 domain (Board = 256) skips redundant canonicality panic on read,
    // while partial u8 domain (TriMap = 27) emits a canonicality bound check.
    let has_canonical_check_branch = |func_name: &str| {
        find_mir_function(&unit, func_name).blocks.iter().any(|b| {
            b.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if call.intrinsic == MirIntrinsic::Panic
                )
            })
        })
    };
    assert!(has_canonical_check_branch("read_tri"));
    assert!(has_canonical_check_branch("write_tri"));

    // Write order stays receiver -> key -> RHS even for mapping-point elements.
    let order_src = r#"
space Cell { axis u32 i ∈ exclusive 8 }
space Bit { axis u32 b ∈ exclusive 2 }
space Board = Cell → Bit
space Patch { axis u32 s ∈ exclusive 2 }
fn recv(field<Patch, point<Board>> f) → field<Patch, point<Board>> { return f }
fn recv_mut(mut field<Patch, point<Board>> f) → mut field<Patch, point<Board>> { return f }
fn key_fn(point<Patch> p) → point<Patch> { return p }
fn rhs_fn(point<Board> b) → point<Board> { return b }
fn read_order(field<Patch, point<Board>> f, point<Patch> p) → point<Board> {
    return recv(f)[key_fn(p)]
}
fn write_order(mut field<Patch, point<Board>> f, point<Patch> p, point<Board> b) {
    recv_mut(mut f)[key_fn(p)] ← rhs_fn(b)
}
"#;
    let order_unit = lower_source_to_mir(order_src);
    let call_names = |func_name: &str| -> Vec<String> {
        let func = find_mir_function(&order_unit, func_name);
        let mut names = Vec::new();
        let mut record_callee = |callee: &MirCallee| {
            let target = match callee {
                MirCallee::Function(id) => order_unit
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|f| f.id == *id),
                MirCallee::Definition { source, .. } => order_unit
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|f| f.source == Some(*source)),
                _ => None,
            };
            if let Some(sym) = target.and_then(|f| f.name) {
                names.push(order_unit.interner.resolve(sym).to_owned());
            }
        };
        let mut queue = std::collections::VecDeque::new();
        if let Some(entry) = func.blocks.first() {
            queue.push_back(entry.id);
        }
        let mut visited = std::collections::BTreeSet::new();
        while let Some(block_id) = queue.pop_front() {
            if !visited.insert(block_id) {
                continue;
            }
            let Some(block) = func.blocks.iter().find(|b| b.id == block_id) else {
                continue;
            };
            for stmt in &block.statements {
                if let MirStatementKind::Call { callee, .. } = &stmt.kind {
                    record_callee(callee);
                }
            }
            match &block.terminator.kind {
                MirTerminatorKind::TryCall { callee, ok_block, .. } => {
                    record_callee(callee);
                    queue.push_back(*ok_block);
                }
                MirTerminatorKind::Goto(next) => queue.push_back(*next),
                MirTerminatorKind::Branch { then_block, else_block, .. } => {
                    queue.push_back(*then_block);
                    queue.push_back(*else_block);
                }
                _ => {}
            }
        }
        names
    };
    assert_eq!(call_names("read_order"), vec!["recv", "key_fn"]);
    assert_eq!(call_names("write_order"), vec!["recv_mut", "key_fn", "rhs_fn"]);

    // Device kernel refusal remains intact (#4460).
    let device_src = r#"
space Cell { axis u32 i ∈ exclusive 8 }
space Bit { axis u32 b ∈ exclusive 2 }
space Board = Cell → Bit
space Patch { axis u32 s ∈ exclusive 2 }
@ kernel
fn read_device(field<Patch, point<Board>> f, point<Patch> p) → point<Board> {
    return f[p]
}
"#;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(device_src, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(
        !analysis.success(),
        "device kernel with mapping-point field parameter must stay refused until #4460"
    );
}

#[test]
fn mapping_power_device_kernel_declines_cleanly() {
    let source = r#"
space S { axis u64 i ∈ 0 ‥ 3 }
space Endo = S → S
kernel step(point<Endo> f) → u64 {
    let point<Endo> _g ← f.power(2)
    return 0
}
"#;
    let options = crate::lower::MirLoweringOptions {
        kernel_lowering: crate::lower::KernelLowering::Device,
        ..crate::lower::MirLoweringOptions::default()
    };
    let err = try_lower_source_to_mir(source, options).expect_err("device mapping power must fail explicitly in MIR");
    assert!(
        err.iter()
            .any(|e| e.issue == "function_space_device_power_not_yet"),
        "expected function_space_device_power_not_yet for device mapping power, got: {err:?}"
    );
}
