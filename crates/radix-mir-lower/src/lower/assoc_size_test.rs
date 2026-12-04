use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

fn corpus_body(case: &str) -> &str {
    let (_, rest) = case
        .split_once("+++ faber\n")
        .expect("behavior case has a Faber source section");
    let end = rest.find("\n+++ ").unwrap_or(rest.len());
    &rest[..end]
}

fn lower_case(case: &str, locale: &str) -> (MirProgram, Vec<(Vec<IndexExpr>, MirFunctionId)>) {
    let source = corpus_body(case);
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
        .unwrap_or_else(|errors| panic!("assoc-size case failed to lower: {errors:?}"));
    let types = &lowered.validated.validation().types;
    let instances = lowered
        .monomorphizations
        .iter()
        .map(|instance| {
            (
                instance
                    .key
                    .shape_args
                    .iter()
                    .map(|&index| types.get_index(index).clone())
                    .collect(),
                instance.function,
            )
        })
        .collect();
    (lowered.validated.program().clone(), instances)
}

#[test]
fn assoc_size_specializes_owner_parameter() {
    let case = include_str!("../../../../corpus/behavior/contract-bound/assoc-size-specialized/main.fab");
    let (program, instances) = lower_case(case, "la");
    let mut pairs = Vec::new();
    for (shape, id) in instances {
        let [IndexExpr::Literal(size)] = shape.as_slice() else {
            continue;
        };
        let function = program.functions.iter().find(|f| f.id == id).unwrap();
        assert_eq!(function.params.len(), 2);
        assert!(function.blocks.iter().any(|block| matches!(
            &block.terminator.kind,
            MirTerminatorKind::Return(Some(MirOperand::Place(place)))
                if *place == MirPlace::local(function.params[1].local)
        )));
        assert!(program.functions.iter().flat_map(|caller| &caller.blocks)
            .flat_map(|block| &block.statements).any(|statement| matches!(
                &statement.kind,
                MirStatementKind::Call { callee: MirCallee::Function(target), args, .. }
                    if *target == id && matches!(args.as_slice(), [_, MirOperand::Constant(MirConstant::Int(value))] if *value == i64::try_from(*size).unwrap())
            )));
        pairs.push(*size);
    }
    pairs.sort_unstable();
    assert_eq!(pairs, [3, 7]);
}

#[test]
fn assoc_size_runtime_witness() {
    let case = include_str!("../../../../corpus/behavior/contract-bound/assoc-size-runtime-witness/main.fab");
    let (program, _) = lower_case(case, "en");
    let witnesses: Vec<_> = program
        .functions
        .iter()
        .flat_map(|function| {
            function.blocks.iter().flat_map(move |block| {
                block
                    .statements
                    .iter()
                    .filter_map(move |statement| match &statement.kind {
                        MirStatementKind::RuntimeCall { call, .. }
                            if matches!(
                                call.intrinsic,
                                MirIntrinsic::TensorShapeSize(MirShapeExpr::TensorAxis { argument: 0, axis: 0 })
                            ) =>
                        {
                            Some((function, &call.args))
                        }
                        _ => None,
                    })
            })
        })
        .collect();
    assert_eq!(witnesses.len(), 1);
    let (method, args) = &witnesses[0];
    assert_eq!(method.params.len(), 2);
    assert_eq!(*args, &vec![MirOperand::Place(MirPlace::local(method.params[1].local))]);
}

#[test]
fn assoc_size_neighbor_method_parameter() {
    let case = include_str!("../../../../corpus/behavior/contract-bound/owner-method-size-witness/main.fab");
    let (program, _) = lower_case(case, "en");
    let witnesses: Vec<_> = program
        .functions
        .iter()
        .flat_map(|function| {
            function.blocks.iter().flat_map(move |block| {
                block
                    .statements
                    .iter()
                    .filter_map(move |statement| match &statement.kind {
                        MirStatementKind::RuntimeCall { call, .. }
                            if matches!(
                                call.intrinsic,
                                MirIntrinsic::TensorShapeSize(MirShapeExpr::TensorAxis { axis: 0, .. })
                            ) =>
                        {
                            Some((function, &call.args))
                        }
                        _ => None,
                    })
            })
        })
        .collect();
    assert_eq!(witnesses.len(), 2);
    let method = witnesses[0].0;
    assert_eq!(method.params.len(), 3);
    let expected: Vec<_> = method.params[1..]
        .iter()
        .map(|param| vec![MirOperand::Place(MirPlace::local(param.local))])
        .collect();
    let actual: Vec<_> = witnesses.iter().map(|(_, args)| (*args).clone()).collect();
    assert_eq!(actual, expected);
}

#[test]
fn assoc_size_shadowed_owner_is_not_a_method_binding() {
    let source = r#"
interface Measured { const size N }
class Box<size D> implements Measured {
    const size N = D
    fn read<size D>(tensor<f32, [D]> shape) → int { return Box.N }
}
"#;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let item = analysis
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find(|item| matches!(item.kind, HirItemKind::Struct(_)))
        .unwrap();
    let HirItemKind::Struct(strukt) = &item.kind else {
        unreachable!()
    };
    let method = &strukt.methods[0];
    let receiver_ty = analysis.types.primitive(Primitive::Int);
    let target = CallableLoweringTarget::Method { struct_item: item, strukt, method, receiver_ty };
    let params = callable_size_type_params(&target);
    assert_eq!(params.len(), 1);
    assert_eq!(params[0].def_id, method.func.type_params[0].def_id);
    assert_ne!(params[0].def_id, strukt.type_params[0].def_id);
}

#[test]
fn assoc_size_applied_runtime_carrier() {
    let case = include_str!("../../../../corpus/behavior/contract-bound/applied-size-runtime-carrier/main.fab");
    let (program, instances) = lower_case(case, "en");
    for (shape, id) in &instances {
        let is_literal = matches!(shape.as_slice(), [IndexExpr::Literal(5)]);
        let is_runtime = matches!(shape.as_slice(), [IndexExpr::Runtime(_)]);
        if !is_literal && !is_runtime {
            continue;
        }
        let function = program
            .functions
            .iter()
            .find(|function| function.id == *id)
            .unwrap();
        assert_eq!(function.params.len(), 2);
        assert!(function.blocks.iter().any(
            |block| matches!(&block.terminator.kind, MirTerminatorKind::Return(Some(MirOperand::Place(place)))
                if *place == MirPlace::local(function.params[1].local))
        ));
        let args = program
            .functions
            .iter()
            .flat_map(|caller| &caller.blocks)
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::Call { callee: MirCallee::Function(target), args, .. } if target == id => Some(args),
                _ => None,
            })
            .expect("specialization is called");
        assert_eq!(args.len(), 2);
        if is_literal {
            assert!(matches!(args[1], MirOperand::Constant(MirConstant::Int(5))));
        } else {
            assert!(matches!(args[1], MirOperand::Place(_)));
        }
    }
    assert!(
        instances
            .iter()
            .any(|(shape, _)| matches!(shape.as_slice(), [IndexExpr::Literal(5)]))
    );
    assert!(
        instances
            .iter()
            .any(|(shape, _)| matches!(shape.as_slice(), [IndexExpr::Runtime(_)]))
    );
}

#[test]
fn assoc_size_forwarded_scalar_carrier() {
    let case = include_str!("../../../../corpus/behavior/contract-bound/forwarded-scalar-size-carrier/main.fab");
    let (program, instances) = lower_case(case, "en");
    assert!(instances.iter().any(|(shape, id)| {
        matches!(shape.as_slice(), [IndexExpr::Runtime(_)])
            && program
                .functions
                .iter()
                .find(|f| f.id == *id)
                .is_some_and(|f| {
                    f.params.len() == 2
                        && f.blocks.iter().flat_map(|b| &b.statements).any(|s| {
                            matches!(&s.kind, MirStatementKind::Call { args, .. } if args.len() == 2
                        && args[1] == MirOperand::Place(MirPlace::local(f.params[1].local)))
                        })
                })
    }));
}

#[test]
fn assoc_size_forwarded_second_scalar_carrier() {
    let case = include_str!("../../../../corpus/behavior/contract-bound/forwarded-second-size-carrier/main.fab");
    let (program, instances) = lower_case(case, "en");
    assert!(instances.iter().any(|(shape, id)| {
        shape.len() == 2
            && shape.iter().all(|s| matches!(s, IndexExpr::Runtime(_)))
            && program
                .functions
                .iter()
                .find(|f| f.id == *id)
                .is_some_and(|f| {
                    f.params.len() == 4
                        && f.blocks.iter().flat_map(|b| &b.statements).any(|s| {
                            matches!(&s.kind, MirStatementKind::Call { args, .. } if args.len() == 4
                        && args[2] == MirOperand::Place(MirPlace::local(f.params[2].local))
                        && args[3] == MirOperand::Place(MirPlace::local(f.params[3].local)))
                        })
                })
    }));
}

#[test]
fn assoc_size_unwitnessed_carrier() {
    let case = include_str!("../../../../corpus/behavior/contract-bound/assoc-size-unwitnessed-carrier/main.fab");
    let (program, instances) = lower_case(case, "en");
    let runtime: Vec<_> = instances
        .iter()
        .filter(|(shape, _)| matches!(shape.as_slice(), [IndexExpr::Runtime(_)]))
        .filter_map(|(_, id)| program.functions.iter().find(|f| f.id == *id))
        .collect();
    let method = runtime
        .iter()
        .find(|f| {
            f.params.len() == 2
                && f.blocks.iter().any(|b| {
                    matches!(
                        &b.terminator.kind, MirTerminatorKind::Return(Some(MirOperand::Place(place)))
                            if *place == MirPlace::local(f.params[1].local)
                    )
                })
        })
        .expect("method returns its hidden owner carrier");
    assert!(runtime.iter().any(|f| {
        f.params.len() == 2
            && f.blocks.iter().flat_map(|b| &b.statements).any(|s| {
                matches!(
                    &s.kind, MirStatementKind::Call { callee: MirCallee::Function(target), args, .. }
                        if *target == method.id && args.len() == 2
                            && args[1] == MirOperand::Place(MirPlace::local(f.params[1].local))
                )
            })
    }));
}

#[test]
fn assoc_size_owner_method_carriers() {
    let case = include_str!("../../../../corpus/behavior/contract-bound/assoc-size-owner-method-carriers/main.fab");
    let (program, instances) = lower_case(case, "en");
    assert!(instances.iter().any(|(shape, id)| {
        matches!(shape.as_slice(), [IndexExpr::Runtime(_), IndexExpr::Literal(7)])
            && program
                .functions
                .iter()
                .find(|f| f.id == *id)
                .is_some_and(|f| {
                    f.params.len() == 3 && f.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(
                    &s.kind, MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, MirIntrinsic::TensorShapeSize(MirShapeExpr::TensorAxis { .. }))
                ))
                })
    }));
}
