//! Package-route class-field materialization refuses a recursive generic field graph.
use super::*;
use radix_types::AppliedArg;
use std::collections::HashMap;

/// A recursive generic genus field must refuse through the package route with the named
/// issue instead of looping the fixed-point rescan.
#[test]
fn package_field_materialization_refuses_a_recursive_generic_field_graph() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let mut interner = Interner::new();
    let t_param = interner.intern("T");
    let next = interner.intern("next");

    let rec_def = DefId(41);
    let rec_struct = types.intern(Type::Struct(rec_def));
    let element_param = types.intern(Type::Param(t_param));
    let pair_param = types.intern(Type::Tuple(vec![element_param, element_param]));
    let declared_next = MirType::semantic(types.intern(Type::Applied(rec_struct, vec![AppliedArg::Type(pair_param)])));
    let concrete_pair = types.intern(Type::Tuple(vec![i32_ty, i32_ty]));
    types.intern(Type::Applied(rec_struct, vec![AppliedArg::Type(concrete_pair)]));

    let mut struct_fields = HashMap::new();
    struct_fields.insert(rec_def, HashMap::from_iter([(next, declared_next)]));
    let mut struct_type_params = HashMap::new();
    struct_type_params.insert(rec_def, vec![t_param]);
    let metadata = PackageStructMetadata { struct_fields: &struct_fields, struct_type_params: &struct_type_params };

    let mut program = MirProgram { functions: Vec::new() };
    let errors = package_instantiate::instantiate_merged_generic_calls(
        &mut program,
        &[],
        &[],
        &mut types,
        &interner,
        Some(&metadata),
    )
    .expect_err("a recursive applied-class field graph must refuse, not loop");
    assert_eq!(errors.len(), 1);
    assert_eq!(
        errors[0].issue,
        "invalid_mir_applied_class_field_materialization_limit_exceeded"
    );
}

/// Exercise the reference program through package specialization after unit lowering.
#[test]
fn package_intersection_bound_reference_instantiation() {
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
    };
    use radix_target::Target;
    let case = include_str!("../../../../corpus/reference/keyword/implet/multi-bound.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load English locale pack");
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions { infer_kernel_helpers: true, ..Default::default() })
        .unwrap_or_else(|errors| panic!("intersection case failed to lower: {errors:?}"));
    let (mut program, context) = lowered.validated.into_parts();
    let mut types = TypeTable::from_snapshot(context.types.snapshot()).unwrap();
    let result = package_instantiate::instantiate_merged_generic_calls(
        &mut program,
        &lowered.generic_templates,
        &lowered.generic_params,
        &mut types,
        &lowered.interner,
        None,
    );
    let instances = result.expect("package instantiation succeeds");
    assert_eq!(instances.len(), 1, "the existing specialization is indexed");
    let instance = &instances[0];
    assert_eq!(instance.key.type_args.len(), 1);
    let witness = instance.key.type_args[0];
    assert!(
        matches!(types.get(witness.semantic_id()), Type::Struct(_)),
        "expected concrete class witness"
    );
    let function = program
        .functions
        .iter()
        .find(|function| function.id == instance.function)
        .unwrap();
    assert_eq!(function.params.len(), 1);
    assert_eq!(function.params[0].ty.semantic_id(), witness.semantic_id());
    let context = context.with_types(&types);
    radix_mir::validate::validate_program(&program, &context).expect("instantiated MIR validates");
}

/// Lower the imported fixture through parsing and analysis and retain its source-less site.
#[test]
fn imported_map_policy_helper_specializes_in_package() {
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
    };
    use radix_target::Target;
    let case = include_str!("../../../../corpus/behavior/generic-params/imported-policy-in-map-helper/math.fab");
    let source = case.split_once("+++ faber\n").unwrap().1;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load English locale pack");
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions { infer_kernel_helpers: true, ..Default::default() })
        .unwrap_or_else(|errors| panic!("policy helper failed to lower: {errors:?}"));
    let sites = &lowered
        .tensor_edge_policy_metadata
        .generic_tensor_policy_helpers;
    assert_eq!(sites.len(), 1, "the map callback must export one deferred site");
    assert_eq!(sites[0].op, MirTensorPolicyOp::SoftmaxMask);
    assert!(lowered.generic_templates.iter().any(|template| template.blocks.iter().any(|block| {
        block.statements.iter().any(|statement| {
            matches!(&statement.kind, MirStatementKind::Call { callee: MirCallee::Function(id), .. } if *id == sites[0].helper)
        })
    })), "the generic template must directly call the synthetic helper");
    let helper = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|f| f.id == sites[0].helper)
        .unwrap();
    assert!(helper.source.is_none(), "the policy site must belong to the synthetic callback");

    // Drive package instantiation with definition calls, as produced for imported templates.
    // The template and callback themselves come from the parsed library fixture above.
    let template = lowered
        .generic_templates
        .iter()
        .find(|template| {
            template.blocks.iter().any(|block| {
                block.statements.iter().any(|statement| matches!(
            &statement.kind, MirStatementKind::Call { callee: MirCallee::Function(id), .. } if *id == sites[0].helper
        ))
            })
        })
        .unwrap();
    let (helper_block, helper_statement) = template
        .blocks
        .iter()
        .enumerate()
        .find_map(|(block_index, block)| {
            block.statements.iter().position(|statement| matches!(
            &statement.kind, MirStatementKind::Call { callee: MirCallee::Function(id), .. } if *id == sites[0].helper
        )).map(|statement_index| (block_index, statement_index))
        })
        .unwrap();
    let source = template.source.unwrap();
    let mut interner = lowered.interner.clone();
    let (mut program, context) = lowered.validated.into_parts();
    let mut types = TypeTable::from_snapshot(context.types.snapshot()).unwrap();
    let mut caller = template.clone();
    caller.id = MirFunctionId(10000);
    caller.source = None;
    caller.blocks.truncate(1);
    caller.blocks[0].statements.clear();
    let destination = radix_mir::MirTempId(caller.temps.iter().map(|temp| temp.id.0).max().unwrap_or(0) + 1);
    caller
        .temps
        .push(radix_mir::MirTemp { id: destination, ty: caller.return_ty, span: caller.span });
    let args = caller
        .params
        .iter()
        .map(|param| radix_mir::MirOperand::Place(radix_mir::MirPlace::local(param.local)))
        .collect::<Vec<_>>();
    caller.blocks[0].terminator.kind = MirTerminatorKind::Return(Some(radix_mir::MirOperand::Temp(destination)));
    for word in ["full", "causal"] {
        interner.intern(word);
        let marker = interner.intern(&radix_types::spell_explicit_policy(word));
        let policy = MirType::semantic(types.intern(Type::Param(marker)));
        caller.blocks[0].statements.push(radix_mir::MirStatement {
            kind: MirStatementKind::Call {
                destination: Some(radix_mir::MirPlace::temp(destination)),
                callee: MirCallee::Definition { source, type_args: vec![policy] },
                args: args.clone(),
            },
            span: caller.span,
        });
    }
    program.functions.push(caller);
    let (instances, _) = package_instantiate::instantiate_merged_generic_calls_with_tensor_edge_policy(
        &mut program,
        &lowered.generic_templates,
        &lowered.generic_params,
        &mut types,
        &interner,
        None,
        &mut Default::default(),
        &package_instantiate::ImportedDeviceIndex::default(),
        &HashMap::new(),
        &Default::default(),
        &lowered.tensor_edge_policy_metadata,
        true,
    )
    .expect("package instantiation must resolve both policies");
    let context = context.with_types(&types);
    radix_mir::validate::validate_program(&program, &context).expect("package-instantiated MIR validates");
    assert_eq!(instances.len(), 2);
    for (word, expected) in [
        ("full", radix_mir::MirCollectionOp::TensorSoftmax),
        ("causal", radix_mir::MirCollectionOp::TensorCausalMaskedSoftmax),
    ] {
        let instance = instances
            .iter()
            .find(|instance| {
                instance.key.source == source
                    && instance
                        .key
                        .policy_args
                        .iter()
                        .any(|sym| interner.resolve(*sym) == word)
            })
            .expect("concrete policy instance");
        let caller = program
            .functions
            .iter()
            .find(|function| function.id == MirFunctionId(10000))
            .unwrap();
        assert!(caller.blocks[0].statements.iter().any(|statement| matches!(
            &statement.kind, MirStatementKind::Call { callee: MirCallee::Function(id), .. } if *id == instance.function
        )), "consumer call must be rewritten to the {word} instance");
        let parent = program
            .functions
            .iter()
            .find(|function| function.id == instance.function)
            .unwrap();
        let MirStatementKind::Call { callee: MirCallee::Function(helper_id), .. } =
            &parent.blocks[helper_block].statements[helper_statement].kind
        else {
            panic!("instance must call its specialized helper");
        };
        let helper_id = *helper_id;
        assert_ne!(helper_id, sites[0].helper, "the generic helper must be cloned");
        let helper = program
            .functions
            .iter()
            .find(|function| function.id == helper_id)
            .unwrap();
        assert!(helper.source.is_none());
        let operation = helper
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { destination: Some(destination), call }
                    if *destination == radix_mir::MirPlace::temp(sites[0].destination) =>
                {
                    match call.intrinsic {
                        MirIntrinsic::Collection(op)
                            if matches!(
                                op,
                                radix_mir::MirCollectionOp::TensorSoftmax
                                    | radix_mir::MirCollectionOp::TensorCausalMaskedSoftmax
                            ) =>
                        {
                            Some(op)
                        }
                        _ => None,
                    }
                }
                _ => None,
            })
            .expect("specialized helper contains softmax");
        assert_eq!(operation, expected, "{word} helper selects its policy operation");
    }
}
