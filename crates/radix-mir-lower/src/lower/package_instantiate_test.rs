#![cfg(feature = "private-tests")]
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
    let metadata = PackageStructMetadata {
        struct_fields: &struct_fields,
        struct_type_params: &struct_type_params,
        assoc_size_supplies: &HashMap::new(),
        size_binding_names: &HashMap::new(),
    };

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
    let case = include_str!("../../../../corpus/reference/keyword/implet/multi-bound.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    with_checked_unit(source, |lowered| {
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
        // The whole bound must be discharged by composition: an `A ∩ B` value left in any
        // instantiated signature would reach capability classification as a union gap.
        for function in &program.functions {
            for ty in function
                .params
                .iter()
                .map(|param| param.ty)
                .chain(std::iter::once(function.return_ty))
            {
                assert!(
                    !matches!(types.get(ty.semantic_id()), Type::Intersection(_)),
                    "no intersection value may survive instantiation in `{}`",
                    function
                        .name
                        .map_or_else(|| "<anonymous>".to_owned(), |name| lowered.interner.resolve(name).to_owned())
                );
            }
        }
        let context = context.with_types(&types);
        radix_mir::validate::validate_program(&program, &context).expect("instantiated MIR validates");
    });
}

fn with_checked_unit(source: &str, check: impl FnOnce(LoweredMirUnit<'_>)) {
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
    };
    use radix_target::Target;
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
        .unwrap_or_else(|errors| panic!("checked source failed to lower: {errors:?}"));
    check(lowered);
}

#[test]
fn forwarded_edge_instances_keep_checked_callback_identities() {
    let source = r#"
class PlainGhost {
    fn remap(vector<signed, size 1> coord) → vector<signed, size 1> { return coord }
}
class ZeroGhost {
    fn remap(vector<signed, size 1> coord) → vector<signed, size 1> { return coord }
    fn transform(vector<signed, size 1> coord, f32 value) → f32 { return -value }
}
fn inner<via P>(tf32[3] base) → tf32[3] {
    return base.shift([1]).edge<via P>().materialize()
}
fn forward<via Q>(tf32[3] base) → tf32[3] { return inner<via Q>(base) }
main {
    let tf32[3] base ← [1.0, 2.0, 3.0] ↦ tf32[3]
    let tf32[3] a ← forward<via wrap>(base)
    let tf32[3] b ← forward<via PlainGhost>(base)
    let tf32[3] c ← forward<via ZeroGhost>(base)
}
"#;
    with_checked_unit(source, |unit| {
        let functions = &unit.validated.program().functions;
        let mut seen = Vec::new();
        for instance in &unit.monomorphizations {
            let function = functions
                .iter()
                .find(|f| f.id == instance.function)
                .unwrap();
            for statement in function.blocks.iter().flat_map(|block| &block.statements) {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    continue;
                };
                let MirIntrinsic::TensorEdgePolicy(policy) = &call.intrinsic else {
                    continue;
                };
                let word = unit.interner.resolve(instance.key.policy_args[0]);
                seen.push(word);
                match policy {
                    MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Wrap) => assert_eq!(word, "wrap"),
                    MirEdgePolicy::Custom { policy_def, remap, transform } => {
                        let callback = |id| {
                            functions
                                .iter()
                                .find(|f| f.id == id)
                                .unwrap()
                                .source
                                .unwrap()
                        };
                        assert_eq!(transform.is_some(), word == "ZeroGhost");
                        assert!(
                            unit.tensor_edge_policy_metadata
                                .providers
                                .iter()
                                .any(|row| {
                                    row.rank == 1
                                        && row
                                            .policy_name
                                            .is_some_and(|name| unit.interner.resolve(name) == word)
                                        && row.selector
                                            == MirTensorEdgePolicySelector::Custom {
                                                policy_def: *policy_def,
                                                remap: callback(*remap),
                                                transform: transform.map(callback),
                                            }
                                })
                        );
                    }
                    other => panic!("unexpected placeholder: {other:?}"),
                }
            }
        }
        seen.sort_unstable();
        assert_eq!(seen, ["PlainGhost", "ZeroGhost", "wrap"]);
    });
}

/// Lower the imported fixture through parsing and analysis and retain its source-less site.
#[test]
fn imported_map_policy_helper_specializes_in_package() {
    check_imported_map_policy_helper(false);
}

#[test]
fn forwarded_map_policy_helper_specializes_in_package() {
    check_imported_map_policy_helper(true);
}

fn check_imported_map_policy_helper(forwarded: bool) {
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
    let mut templates = lowered.generic_templates.clone();
    if forwarded {
        // Insert two concrete source-less forwarding helpers between the template and site.
        let mut wrapper = program
            .functions
            .iter()
            .find(|f| f.id == sites[0].helper)
            .unwrap()
            .clone();
        wrapper.blocks.truncate(1);
        wrapper.blocks[0].statements.clear();
        let destination = radix_mir::MirTempId(
            wrapper
                .temps
                .iter()
                .map(|temp| temp.id.0)
                .max()
                .unwrap_or(0)
                + 1,
        );
        wrapper
            .temps
            .push(radix_mir::MirTemp { id: destination, ty: wrapper.return_ty, span: wrapper.span });
        let args = wrapper
            .params
            .iter()
            .map(|param| radix_mir::MirOperand::Place(radix_mir::MirPlace::local(param.local)))
            .collect();
        wrapper.blocks[0].statements.push(radix_mir::MirStatement {
            kind: MirStatementKind::Call {
                destination: Some(radix_mir::MirPlace::temp(destination)),
                callee: MirCallee::Function(sites[0].helper),
                args,
            },
            span: wrapper.span,
        });
        wrapper.blocks[0].terminator.kind = MirTerminatorKind::Return(Some(radix_mir::MirOperand::Temp(destination)));
        assert!(!super::monomorphize::function_contains_param(&types, &wrapper));
        wrapper.id = MirFunctionId(10001);
        program.functions.push(wrapper.clone());
        wrapper.id = MirFunctionId(10002);
        if let MirStatementKind::Call { callee, .. } = &mut wrapper.blocks[0].statements[0].kind {
            *callee = MirCallee::Function(MirFunctionId(10001));
        }
        // A TryCall edge also propagates eligibility; an unrelated self-cycle remains
        // ineligible. These bodies only exercise the graph classifier.
        let mut try_wrapper = wrapper.clone();
        try_wrapper.id = MirFunctionId(10003);
        try_wrapper.blocks[0].statements.clear();
        try_wrapper.blocks[0].terminator.kind = MirTerminatorKind::TryCall {
            destination: Some(radix_mir::MirPlace::temp(destination)),
            callee: MirCallee::Function(MirFunctionId(10002)),
            args: vec![],
            ok_block: radix_mir::MirBlockId(0),
            error_place: radix_mir::MirPlace::temp(destination),
            error_block: radix_mir::MirBlockId(0),
        };
        let mut cycle = wrapper.clone();
        cycle.id = MirFunctionId(10004);
        if let MirStatementKind::Call { callee, .. } = &mut cycle.blocks[0].statements[0].kind {
            *callee = MirCallee::Function(cycle.id);
        }
        let mut eligible = handroll::FxHashSet::default();
        eligible.insert(sites[0].helper);
        let inner = program
            .functions
            .iter()
            .find(|f| f.id == MirFunctionId(10001))
            .unwrap();
        package_instantiate::propagate_synthetic_helper_eligibility(
            &[&try_wrapper, &wrapper, inner, &cycle],
            &mut eligible,
        );
        assert!(eligible.contains(&try_wrapper.id));
        assert!(eligible.contains(&wrapper.id));
        assert!(eligible.contains(&inner.id));
        assert!(!eligible.contains(&cycle.id));
        // Exercise clone reuse on a recursive edge in a separate, unreachable block.
        let mut recursive_block = wrapper.blocks[0].clone();
        recursive_block.id = radix_mir::MirBlockId(1);
        if let MirStatementKind::Call { callee, .. } = &mut recursive_block.statements[0].kind {
            *callee = MirCallee::Function(wrapper.id);
        }
        wrapper.blocks.push(recursive_block);
        program.functions.push(wrapper);
        let template = templates
            .iter_mut()
            .find(|t| t.source == Some(source))
            .unwrap();
        if let MirStatementKind::Call { callee, .. } =
            &mut template.blocks[helper_block].statements[helper_statement].kind
        {
            *callee = MirCallee::Function(MirFunctionId(10002));
        }
    }
    let (instances, _) = package_instantiate::instantiate_merged_generic_calls_with_tensor_edge_policy(
        &mut program,
        &templates,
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
    assert_eq!(
        lowered
            .tensor_edge_policy_metadata
            .generic_tensor_policy_helpers
            .len(),
        1
    );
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
        let mut helper_id = *helper_id;
        if forwarded {
            for original in [MirFunctionId(10002), MirFunctionId(10001)] {
                assert_ne!(helper_id, original, "forwarder must be cloned");
                let wrapper = program
                    .functions
                    .iter()
                    .find(|f| f.id == helper_id)
                    .unwrap();
                if original == MirFunctionId(10002) {
                    assert!(matches!(&wrapper.blocks[1].statements[0].kind,
                        MirStatementKind::Call { callee: MirCallee::Function(id), .. } if *id == helper_id));
                }
                let MirStatementKind::Call { callee: MirCallee::Function(next), .. } =
                    &wrapper.blocks[0].statements[0].kind
                else {
                    panic!("forwarder call")
                };
                helper_id = *next;
            }
        }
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
                    if matches!(sites[0].destination, MirTensorPolicyDestination::Temp(id) if *destination == radix_mir::MirPlace::temp(id)) =>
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

/// Exported generic bodies keep function-local seeds, while host templates stay unchanged.
#[test]
fn exported_device_generic_templates_carry_narrow_stores() {
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
    };
    use radix_target::Target;
    let case = include_str!("../../../../corpus/behavior/kernel-carrier/imported-generic-device/math.fab");
    let source = format!(
        "{}\nmain {{ let ti32[4] a ← ti32[4] {{}}\n print scaled(a, 6)\n print safe(a, 7) }}",
        case.split_once("+++ faber\n").unwrap().1
    );
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load English locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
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
    let device = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("device lowering");
    let host = lower_analyzed_unit(
        view,
        MirLoweringOptions { kernel_lowering: KernelLowering::Host, ..Default::default() },
    )
    .expect("host lowering");
    let check = |lowered: &LoweredMirUnit<'_>, name: &str| {
        let function = lowered
            .generic_templates
            .iter()
            .find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == name))
            .expect("generic template");
        let statements = function
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .collect::<Vec<_>>();
        let wide = statements.iter().any(|s| matches!(&s.kind, MirStatementKind::Assign { value, .. }
            if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })
            && matches!(lowered.validated.validation().types.get(value.ty.semantic_id()), Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I64))));
        let checked = statements.iter().any(|s| matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. }
            if matches!(&call.intrinsic, radix_mir::MirIntrinsic::Convert(c) if c.store.is_some()
                && matches!(lowered.validated.validation().types.get(c.source_ty.semantic_id()), Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I64)))));
        (wide, checked)
    };
    let scaled = device
        .generic_templates
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|n| device.interner.resolve(n) == "scaled")
        })
        .unwrap();
    let statements = scaled
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .collect::<Vec<_>>();
    let product = statements
        .iter()
        .find_map(|s| match &s.kind {
            MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Temp(temp), projections }, value }
                if projections.is_empty() && matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. }) =>
            {
                Some(*temp)
            }
            _ => None,
        })
        .expect("product temporary");
    let copied = statements
        .iter()
        .find_map(|s| match &s.kind {
            MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Temp(temp), projections }, value }
                if projections.is_empty()
                    && matches!(value.kind, MirValueKind::Operand(MirOperand::Temp(id)) if id == product) =>
            {
                Some(*temp)
            }
            _ => None,
        })
        .expect("wide product copy");
    assert!(statements.iter().any(|s| matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. }
        if call.args == [MirOperand::Temp(copied)] && matches!(&call.intrinsic, radix_mir::MirIntrinsic::Convert(c)
            if c.store.is_some() && matches!(device.validated.validation().types.get(c.target_ty.semantic_id()), Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I32))))));
    assert_eq!(check(&device, "scaled"), (true, true));
    assert_eq!(check(&host, "scaled"), (false, false));
    assert_eq!(check(&device, "safe"), (false, false));
    let safe = device
        .generic_templates
        .iter()
        .find(|f| f.name.is_some_and(|n| device.interner.resolve(n) == "safe"))
        .unwrap();
    assert!(safe.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind,
        MirStatementKind::Assign { value, .. } if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Add, .. })
        && matches!(device.validated.validation().types.get(value.ty.semantic_id()), Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I32)))));
    let binary_id = |function: &MirFunction| {
        function
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .find_map(|s| match &s.kind {
                MirStatementKind::Assign { value, .. } if matches!(value.kind, MirValueKind::Binary { .. }) => {
                    Some(value.id)
                }
                _ => None,
            })
            .unwrap()
    };
    assert_ne!(scaled.id, safe.id);
    assert_eq!(binary_id(scaled), binary_id(safe), "value IDs are function-local");

    // Model the definition calls emitted by a downstream package, then inspect the
    // actual package-created instances rather than just the exported templates.
    let templates = device.generic_templates.clone();
    let params = device.generic_params.clone();
    let interner = device.interner.clone();
    let (mut program, context) = device.validated.into_parts();
    let mut types = TypeTable::from_snapshot(context.types.snapshot()).unwrap();
    // Replace unit-local instances with the definition calls a package importer emits.
    let local_instances: HashMap<_, _> = program
        .functions
        .iter()
        .filter_map(|f| {
            f.source
                .filter(|source| templates.iter().any(|t| t.source == Some(*source)))
                .map(|source| (f.id, source))
        })
        .collect();
    assert_eq!(local_instances.len(), 2);
    program
        .functions
        .retain(|f| !local_instances.contains_key(&f.id));
    let mut rewritten = 0;
    for function in &mut program.functions {
        for statement in function.blocks.iter_mut().flat_map(|b| &mut b.statements) {
            if let MirStatementKind::Call { callee, .. } = &mut statement.kind {
                if let MirCallee::Function(id) = callee {
                    if let Some(source) = local_instances.get(id) {
                        *callee = MirCallee::Definition { source: *source, type_args: vec![] };
                        rewritten += 1;
                    }
                }
            }
        }
    }
    assert_eq!(rewritten, 2);
    let instances = package_instantiate::instantiate_merged_generic_calls(
        &mut program,
        &templates,
        &params,
        &mut types,
        &interner,
        None,
    )
    .expect("downstream specialization succeeds");
    let instantiated_context = context.with_types(&types);
    radix_mir::validate::validate_program(&program, &instantiated_context).expect("package-instantiated MIR validates");
    for name in ["scaled", "safe"] {
        let template = templates
            .iter()
            .find(|f| f.name.is_some_and(|n| interner.resolve(n) == name))
            .unwrap();
        let instance = instances
            .iter()
            .find(|i| Some(i.key.source) == template.source)
            .expect("package instance");
        let function = program
            .functions
            .iter()
            .find(|f| f.id == instance.function)
            .unwrap();
        let statements: Vec<_> = function.blocks.iter().flat_map(|b| &b.statements).collect();
        let product = statements.iter().find_map(|s| match &s.kind {
            MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Temp(temp), projections }, value }
                if projections.is_empty()
                    && matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })
                    && matches!(
                        types.get(value.ty.semantic_id()),
                        Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I64)
                    ) =>
            {
                Some(*temp)
            }
            _ => None,
        });
        if name == "scaled" {
            let product = product.expect("specialized multiplication is i64");
            let copied = statements
                .iter()
                .find_map(|s| match &s.kind {
                    MirStatementKind::Assign {
                        place: MirPlace { base: MirPlaceBase::Temp(temp), projections },
                        value,
                    } if projections.is_empty()
                        && matches!(value.kind, MirValueKind::Operand(MirOperand::Temp(id)) if id == product) =>
                    {
                        Some(*temp)
                    }
                    _ => None,
                })
                .expect("specialized product copy");
            assert!(statements.iter().any(|s| matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. }
                if call.args == [MirOperand::Temp(copied)] && matches!(&call.intrinsic, radix_mir::MirIntrinsic::Convert(c)
                if c.store.is_some() && matches!(types.get(c.source_ty.semantic_id()), Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I64))
                && matches!(types.get(c.target_ty.semantic_id()), Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I32))))));
        } else {
            assert!(product.is_none());
            assert!(
                !statements
                    .iter()
                    .any(|s| matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. }
                if matches!(&call.intrinsic, radix_mir::MirIntrinsic::Convert(c) if c.store.is_some())))
            );
        }
    }
}
