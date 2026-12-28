#![cfg(feature = "private-tests")]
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
    let (program, instances, _) = lower_source(source, locale);
    (program, instances)
}

fn lower_source(source: &str, locale: &str) -> (MirProgram, Vec<(Vec<IndexExpr>, MirFunctionId)>, TypeTable) {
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
    (lowered.validated.program().clone(), instances, types.as_table().clone())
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
    fn read<size D>(tensor<f32, [D]> shape) → signed { return Box.N }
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

#[test]
fn assoc_size_shadowed_axis_carrier() {
    let case = include_str!("../../../../corpus/behavior/contract-bound/assoc-size-shadowed-axis-carrier/main.fab");
    let (program, instances) = lower_case(case, "en");
    let method_ids: Vec<_> = instances
        .iter()
        .filter_map(|(shape, id)| {
            matches!(shape.as_slice(), [IndexExpr::Literal(5), IndexExpr::Runtime(_)]).then_some(*id)
        })
        .collect();
    assert_eq!(method_ids.len(), 7);
    let mut owner_read = false;
    let mut method_read = false;
    let mut calls = 0;
    for caller in &program.functions {
        if caller.params.len() != 3 {
            continue;
        }
        for block in &caller.blocks {
            for window in block.statements.windows(3) {
                let [read, convert, call] = window else { unreachable!() };
                let MirStatementKind::Call { callee: MirCallee::Function(target), args, .. } = &call.kind else {
                    continue;
                };
                if !method_ids.contains(target) || matches!(args.get(1), Some(MirOperand::Constant(_))) {
                    continue;
                }
                calls += 1;
                let callee = program.functions.iter().find(|f| f.id == *target).unwrap();
                assert_eq!(callee.params.len(), 3);
                assert_eq!(args.len(), callee.params.len());
                assert_eq!(args[0], MirOperand::Place(MirPlace::local(caller.params[0].local)));
                assert_eq!(args[1], MirOperand::Place(MirPlace::local(caller.params[2].local)));
                let MirStatementKind::RuntimeCall { destination: Some(read_place), call: read_call } = &read.kind
                else {
                    panic!("missing axis read")
                };
                assert!(matches!(
                    read_call.intrinsic,
                    MirIntrinsic::TensorShapeSize(MirShapeExpr::TensorAxis { argument: 0, axis: 1 })
                ));
                assert_eq!(read_call.args, [MirOperand::Place(MirPlace::local(caller.params[1].local))]);
                let MirStatementKind::RuntimeCall { destination: Some(convert_place), call: conversion } =
                    &convert.kind
                else {
                    panic!("missing size conversion")
                };
                assert!(matches!(conversion.intrinsic, MirIntrinsic::Convert(_)));
                assert_eq!(
                    conversion.args,
                    [MirOperand::Temp(match read_place.base {
                        radix_mir::MirPlaceBase::Temp(id) => id,
                        _ => panic!("axis read is not a temporary"),
                    })]
                );
                assert_eq!(
                    args[2],
                    MirOperand::Temp(match convert_place.base {
                        radix_mir::MirPlaceBase::Temp(id) => id,
                        _ => panic!("conversion is not a temporary"),
                    })
                );
                owner_read |= callee.blocks.iter().any(|block| matches!(&block.terminator.kind,
                    MirTerminatorKind::Return(Some(MirOperand::Place(place))) if *place == MirPlace::local(callee.params[2].local)));
                method_read |= callee.blocks.iter().flat_map(|block| &block.statements).any(|statement| matches!(&statement.kind,
                    MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::TensorShapeSize(MirShapeExpr::TensorAxis { argument: 0, axis: 0 })) && call.args == [MirOperand::Place(MirPlace::local(callee.params[1].local))]));
            }
        }
    }
    assert_eq!(calls, 3);
    assert!(owner_read && method_read);

    let relays: Vec<_> = method_ids
        .iter()
        .filter_map(|id| program.functions.iter().find(|f| f.id == *id))
        .filter(|f| {
            f.blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|statement| {
                    matches!(&statement.kind, MirStatementKind::Call { callee: MirCallee::Function(_), .. })
                })
        })
        .collect();
    assert!(relays.iter().any(|f| f.params[1].ty == f.params[2].ty), "missing scalar relay");
    assert!(relays.iter().any(|f| f.params[1].ty != f.params[2].ty), "missing tensor relay");
    for relay in relays {
        let args = relay
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::Call { callee: MirCallee::Function(_), args, .. } => Some(args),
                _ => None,
            })
            .unwrap();
        assert_eq!(args.len(), 3);
        assert_eq!(args[2], MirOperand::Place(MirPlace::local(relay.params[2].local)));
        assert_ne!(args[2], MirOperand::Place(MirPlace::local(relay.params[1].local)));
    }
    assert!(program.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|statement|
        matches!(&statement.kind, MirStatementKind::Call { callee: MirCallee::Function(target), args, .. }
            if method_ids.contains(target) && args.len() == 3 && args[1] == MirOperand::Constant(MirConstant::Int(5))
                && matches!(args[2], MirOperand::Temp(_)))));
}

#[test]
fn assoc_size_projection_static_signature() {
    let source = "implendum Forma { fixum magnitudo D }
        genus Fixed implet Forma { fixum magnitudo D = 3 }
        functio f<M implet Forma>(tensor<f32, [M.D]> x) {}
        functio call(tensor<f32, [3]> x) { f<Fixed>(x) }";
    let (program, instances, types) = lower_source(source, "la");
    let (_, id) = instances
        .iter()
        .find(|(sizes, _)| sizes.is_empty())
        .expect("type-only instance");
    let function = program
        .functions
        .iter()
        .find(|function| function.id == *id)
        .unwrap();
    let Type::Tensor(_, shape) = types.get(function.params[0].ty.semantic_id()) else {
        panic!("expected tensor")
    };
    let IndexExpr::Tuple(dims) = types.get_index(*shape) else {
        panic!("expected shape")
    };
    assert!(matches!(types.get_index(dims[0]), IndexExpr::Literal(3)));
}

#[test]
fn assoc_size_projection_inferred_from_tensor_only() {
    for source in [
        "implendum Forma { fixum magnitudo D }\n\
         genus Fixed implet Forma { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma>(tensor<f32, [M.D]> x) → tensor<f32, [M.D]> { redde x }\n\
         functio call(tensor<f32, [3]> x) { sit _ y ← f(x) }",
        "implendum Forma { fixum magnitudo D }\n\
         genus Fixed implet Forma { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma, magnitudo N>(tensor<f32, [M.D, N]> x) {}\n\
         functio call(tensor<f32, [3, 2]> x) { f<magnitudo 2>(x) }",
    ] {
        let (_, instances, _) = lower_source(source, "la");
        assert!(!instances.is_empty());
    }
}

#[test]
fn assoc_size_projection_inferred_signature() {
    let source = "implendum Forma { fixum magnitudo D }
        genus Fixed implet Forma { fixum magnitudo D = 3 }
        functio f<M implet Forma>(M box, tensor<f32, [M.D]> x) {}
        functio call(Fixed box, tensor<f32, [3]> x) { f(box, x) }";
    let (program, instances, types) = lower_source(source, "la");
    let (_, id) = instances
        .iter()
        .find(|(sizes, _)| sizes.is_empty())
        .expect("type-only instance");
    let function = program
        .functions
        .iter()
        .find(|function| function.id == *id)
        .unwrap();
    let Type::Tensor(_, shape) = types.get(function.params[1].ty.semantic_id()) else {
        panic!("expected tensor")
    };
    let IndexExpr::Tuple(dims) = types.get_index(*shape) else {
        panic!("expected shape")
    };
    assert!(matches!(types.get_index(dims[0]), IndexExpr::Literal(3)));
}

#[test]
fn assoc_size_projection_forwarded_runtime_signature() {
    let source = r#"
interface Measured {
    const size N
}

class Box<size D> implements Measured {
    const size N = D
}

fn leaf<M implements Measured>(tensor<f32, [M.N]> x) {}

fn forward<A implements Measured>(tensor<f32, [A.N]> x) {
    leaf<A>(x)
}

fn first(signed n) {
    let size D ← n
    let tensor<f32, [size D]> x ← tf32[size D] {}
    forward<Box<size D>>(x)
}

fn second(signed n) {
    let size E ← n
    let tensor<f32, [size E]> x ← tf32[size E] {}
    forward<Box<size E>>(x)
}
"#;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let ast = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(ast, &config, &mut parsed.interner);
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
        .unwrap_or_else(|errors| panic!("forwarded runtime projection failed to lower: {errors:?}"));
    let program = lowered.validated.program();
    let types = lowered.validated.validation().types.as_table();
    let interner = &lowered.interner;

    // Associated-size projections never populate declaration-ordered `shape_args`.
    assert_eq!(lowered.monomorphizations.len(), 4);
    assert!(
        lowered
            .monomorphizations
            .iter()
            .all(|instance| instance.key.shape_args.is_empty()),
        "projections must not create ordinary generic size arguments"
    );

    let mut checked_callers = Vec::new();
    for (caller_name, binding_name) in [("first", "D"), ("second", "E")] {
        let caller = program
            .functions
            .iter()
            .find(|function| function.name.map(|sym| interner.resolve(sym)) == Some(caller_name))
            .unwrap_or_else(|| panic!("missing caller {caller_name}"));
        let binding_local = caller
            .locals
            .iter()
            .find(|local| local.name.map(|sym| interner.resolve(sym)) == Some(binding_name))
            .unwrap_or_else(|| panic!("missing runtime size local {binding_name} in {caller_name}"))
            .id;

        let (forward_id, forward_args) = caller
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::Call { callee: MirCallee::Function(target), args, .. } => Some((*target, args)),
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing call to forward in {caller_name}"));
        assert_eq!(
            forward_args.len(),
            2,
            "caller {caller_name} must pass tensor and hidden scalar carrier"
        );
        assert_eq!(
            forward_args[1],
            MirOperand::Place(MirPlace::local(binding_local)),
            "caller {caller_name} must supply its own captured witness {binding_name}"
        );

        let forward = program
            .functions
            .iter()
            .find(|function| function.id == forward_id)
            .expect("forward instance");
        assert_eq!(forward.params.len(), 2);
        let forward_carrier = MirOperand::Place(MirPlace::local(forward.params[1].local));
        let forward_dim = match types.get(forward.params[0].ty.semantic_id()) {
            Type::Tensor(_, shape) => match types.get_index(*shape) {
                IndexExpr::Tuple(dims) => types.get_index(dims[0]).clone(),
                other => panic!("expected tuple shape in forward, got {other:?}"),
            },
            other => panic!("expected tensor param in forward, got {other:?}"),
        };
        let IndexExpr::Runtime(forward_extent) = forward_dim else {
            panic!("expected runtime witness in forward, got {forward_dim:?}");
        };
        assert!(
            matches!(forward_extent, radix_types::RuntimeExtentId::ScalarBinding(_)),
            "forward witness must remain tied to caller's ScalarBinding, got {forward_extent:?}"
        );
        let forward_entry_check = forward
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::TensorShapeCheck(_)) =>
                {
                    Some(call)
                }
                _ => None,
            })
            .expect("forward retains runtime entry TensorShapeCheck");
        assert!(
            forward_entry_check.args.contains(&forward_carrier),
            "forward entry shape check must consume its own hidden scalar carrier"
        );
        assert!(
            !forward_entry_check
                .args
                .iter()
                .any(|arg| matches!(arg, MirOperand::Constant(MirConstant::ShapeSize { .. }))),
            "forward entry shape check must not retain ShapeSize placeholder"
        );

        let (leaf_id, leaf_args) = forward
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::Call { callee: MirCallee::Function(target), args, .. } => Some((*target, args)),
                _ => None,
            })
            .expect("forward calls specialized leaf");
        assert_eq!(leaf_args.len(), 2, "forward must forward its hidden carrier formal to leaf");
        assert_eq!(
            leaf_args[1], forward_carrier,
            "forward must pass its own hidden scalar formal, not an originating caller local"
        );

        let leaf = program
            .functions
            .iter()
            .find(|function| function.id == leaf_id)
            .expect("leaf instance");
        assert_eq!(leaf.params.len(), 2);
        let leaf_carrier = MirOperand::Place(MirPlace::local(leaf.params[1].local));
        let leaf_dim = match types.get(leaf.params[0].ty.semantic_id()) {
            Type::Tensor(_, shape) => match types.get_index(*shape) {
                IndexExpr::Tuple(dims) => types.get_index(dims[0]).clone(),
                other => panic!("expected tuple shape in leaf, got {other:?}"),
            },
            other => panic!("expected tensor param in leaf, got {other:?}"),
        };
        assert_eq!(
            leaf_dim,
            IndexExpr::Runtime(forward_extent.clone()),
            "leaf witness must match forwarded caller witness"
        );
        let leaf_entry_check = leaf
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::TensorShapeCheck(_)) =>
                {
                    Some(call)
                }
                _ => None,
            })
            .expect("leaf retains runtime entry TensorShapeCheck");
        assert!(
            leaf_entry_check.args.contains(&leaf_carrier),
            "leaf entry shape check must consume its own hidden scalar carrier"
        );
        assert!(
            !leaf_entry_check
                .args
                .iter()
                .any(|arg| matches!(arg, MirOperand::Constant(MirConstant::ShapeSize { .. }))),
            "leaf entry shape check must not retain ShapeSize placeholder"
        );

        checked_callers.push((forward_id, leaf_id, forward_extent));
    }

    assert_ne!(
        checked_callers[0].0, checked_callers[1].0,
        "distinct callers must not collapse forward instances"
    );
    assert_ne!(
        checked_callers[0].1, checked_callers[1].1,
        "distinct callers must not collapse leaf instances"
    );
    assert_ne!(
        checked_callers[0].2, checked_callers[1].2,
        "distinct callers must preserve distinct runtime witnesses"
    );
    for function in &program.functions {
        let mut copy = function.clone();
        assert!(
            !radix_mir::generic::function_contains_shape_size(&mut copy),
            "validated MIR must not retain any ShapeSize placeholder"
        );
    }
}

#[test]
fn assoc_size_projection_absent_evidence() {
    let source = r#"
interface Measured {
    const size N
}

class Fixed implements Measured {
    const size N = 3
}

fn leaf<M implements Measured>(tensor<f32, [M.N]> x) {}

fn call(tensor<f32, [3]> x) {
    leaf<Fixed>(x)
}
"#;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let ast = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(ast, &config, &mut parsed.interner);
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
        .unwrap_or_else(|errors| panic!("baseline static projection failed to lower: {errors:?}"));
    let interner = &lowered.interner;
    let mut monomorphization = lowered
        .monomorphizations
        .iter()
        .find(|instance| instance.key.shape_args.is_empty())
        .expect("type-only monomorphization")
        .clone();
    monomorphization.key.type_args.clear();
    let template = lowered
        .generic_templates
        .iter()
        .find(|function| function.source == Some(monomorphization.key.source))
        .expect("retained generic template");

    // Finalize the real template with projection resolution enabled but no type supply.
    let mut candidate = template.clone();
    candidate.id = monomorphization.function;
    let mut types = lowered.validated.validation().types.as_table().clone();
    let mut functions = vec![candidate];
    let errors = monomorphize::finalize_monomorphized_shapes_with_device_metadata(
        hir,
        &mut types,
        &mut functions,
        &[monomorphization],
        None,
        Some((&analysis.resolver, &lowered.interner)),
        None,
    );

    let Type::Tensor(_, shape) = types.get(functions[0].params[0].ty.semantic_id()) else {
        panic!("expected tensor param");
    };
    let IndexExpr::Tuple(dims) = types.get_index(*shape) else {
        panic!("expected tuple shape");
    };
    let IndexExpr::Param(projection_sym) = types.get_index(dims[0]) else {
        panic!(
            "absent projection evidence must stay symbolic, not fabricate a concrete dimension: {:?}",
            types.get_index(dims[0])
        );
    };
    assert_eq!(
        radix_types::parse_assoc_size(interner.resolve(*projection_sym)),
        Some(("M", "N"))
    );

    let surviving_shape_size = functions[0]
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(call.intrinsic, MirIntrinsic::TensorShapeCheck(_)) =>
            {
                call.args.iter().any(|arg| match arg {
                    MirOperand::Constant(MirConstant::ShapeSize { shape, axis: None }) => {
                        matches!(types.get_index(*shape), IndexExpr::Param(sym) if sym == projection_sym)
                    }
                    _ => false,
                })
            }
            _ => false,
        });
    assert!(
        surviving_shape_size,
        "executable TensorShapeCheck must retain unresolved ShapeSize rather than fabricating a literal"
    );
    let unresolved_param_issue = format!(
        "invalid_mir_function_f{}_contains_unresolved_generic_type_parameter",
        functions[0].id.0
    );
    assert!(
        errors
            .iter()
            .any(|error| error.issue == unresolved_param_issue),
        "expected unresolved generic type parameter validation error, got: {errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "invalid_mir_unresolved_shape_size_constant_survives_monomorphization"),
        "expected unresolved shape-size survivor validation error, got: {errors:?}"
    );
}

#[test]
fn assoc_size_projection_explicit_forward() {
    let source = r#"
interface Measured { const size N }
class Fixed implements Measured { const size N = 3 }
class Box<size D> implements Measured { const size N = D }
fn consume<size D>(signed x) → signed { return D }
fn forward<M implements Measured>(signed x) → signed { return consume<size M.N>(x) }
fn call(signed x) → signed { return forward<Fixed>(x) }
fn first(signed n) → signed {
    let size A ← n
    return forward<Box<size A>>(n)
}
fn second(signed n) → signed {
    let size B ← n
    return forward<Box<size B>>(n)
}
"#;
    let (program, instances, _) = lower_source(source, "en");
    let literal = instances
        .iter()
        .find(|(shape, _)| matches!(shape.as_slice(), [IndexExpr::Literal(3)]))
        .expect("literal projection");
    let leaf = program
        .functions
        .iter()
        .find(|f| f.id == literal.1)
        .unwrap();
    assert_eq!(leaf.params.len(), 2, "literal size uses the ordinary size formal only");
    assert!(leaf.blocks.iter().any(|b| matches!(&b.terminator.kind, MirTerminatorKind::Return(Some(MirOperand::Place(place))) if *place == MirPlace::local(leaf.params[1].local))));
    assert!(program.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|s| matches!(&s.kind, MirStatementKind::Call { callee: MirCallee::Function(id), args, .. } if *id == leaf.id && args.len() == 2 && args.last() == Some(&MirOperand::Constant(MirConstant::Int(3))))));
    let runtime: Vec<_> = instances
        .iter()
        .filter(|(shape, _)| matches!(shape.as_slice(), [IndexExpr::Runtime(_)]))
        .collect();
    assert_eq!(runtime.len(), 2, "distinct runtime witness instances");
    assert_ne!(runtime[0].0, runtime[1].0);
    for (_, id) in runtime {
        let leaf = program.functions.iter().find(|f| f.id == *id).unwrap();
        assert_eq!(leaf.params.len(), 2, "forwarded size uses the ordinary size formal only");
        assert!(leaf.blocks.iter().any(|b| matches!(&b.terminator.kind, MirTerminatorKind::Return(Some(MirOperand::Place(place))) if *place == MirPlace::local(leaf.params[1].local))));
        assert!(program.functions.iter().any(|f| f.params.len() == 2 && f.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind, MirStatementKind::Call { callee: MirCallee::Function(target), args, .. } if *target == *id && args.len() == 2 && args.last() == Some(&MirOperand::Place(MirPlace::local(f.params[1].local)))))));
    }
}

#[test]
fn assoc_size_projection_value_reads() {
    let source = r#"
interface Measured { const size N }
class Fixed implements Measured { const size N = 3 }
class Box<size D> implements Measured { const size N = D }
fn read<M implements Measured>() → signed { return size M.N }
fn fixed() → signed { return read<Fixed>() }
fn first(signed n) → signed { let size A ← n return read<Box<size A>>() }
fn second(signed n) → signed { let size B ← n return read<Box<size B>>() }
"#;
    let (program, instances, _) = lower_source(source, "en");
    assert_eq!(instances.len(), 3);
    let mut ids = Vec::new();
    for (_, id) in &instances {
        let function = program.functions.iter().find(|f| f.id == *id).unwrap();
        let [(place, operand)] = function
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .filter_map(|s| {
                if let MirStatementKind::Assign { place, value } = &s.kind
                    && let MirValueKind::Operand(operand) = &value.kind
                {
                    Some((place, operand))
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        assert!(function.blocks.iter().any(|b| matches!(&b.terminator.kind,
            MirTerminatorKind::Return(Some(MirOperand::Temp(temp))) if place.base == MirPlaceBase::Temp(*temp))));
        if function.params.is_empty() {
            assert_eq!(*operand, MirOperand::Constant(MirConstant::Int(3)));
        } else {
            assert_eq!(function.params.len(), 1);
            assert_eq!(*operand, MirOperand::Place(MirPlace::local(function.params[0].local)));
            ids.push(*id);
        }
    }
    assert_eq!(ids.len(), 2);
    assert_ne!(ids[0], ids[1]);
    for id in ids {
        let caller = program
            .functions
            .iter()
            .find(|f| {
                f.blocks.iter().flat_map(|b| &b.statements).any(|s|
            matches!(&s.kind, MirStatementKind::Call { callee: MirCallee::Function(target), .. } if *target == id))
            })
            .unwrap();
        let calls: Vec<_> = caller
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::Call { callee: MirCallee::Function(target), args, .. } if *target == id => Some(args),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].len(), 1);
        let MirOperand::Place(carrier) = &calls[0][0] else {
            panic!("missing scalar carrier")
        };
        assert_ne!(*carrier, MirPlace::local(caller.params[0].local));
        assert!(caller.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind,
            MirStatementKind::Assign { place, value } if place == carrier && matches!(&value.kind,
                MirValueKind::Operand(MirOperand::Place(source)) if *source == MirPlace::local(caller.params[0].local)))));
        assert_eq!(
            caller
                .blocks
                .iter()
                .flat_map(|b| &b.statements)
                .filter(|s| matches!(&s.kind,
            MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::TensorShapeCheck(_))))
                .count(),
            1
        );
    }
}

#[test]
fn assoc_size_projection_runtime_tensor_forward() {
    let case = include_str!("../../../../corpus/behavior/contract-bound/assoc-size-projection-run-runtime/main.fab");
    let source = corpus_body(case)
        .replace("import from \"norma:console\"", "")
        .replace(
            "console.out ⇇ \"§\\n\"(consume<size M.N>(shape))",
            "let signed first ← consume<size M.N>(shape)",
        )
        .replace("console.out ⇇ \"§\\n\"(size M.N)", "let signed second ← size M.N");
    super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
        &source,
        "en",
        true,
        false,
        |validated, interner| {
            let program = validated.program();
            let forward = program
                .functions
                .iter()
                .find(|f| {
                    f.name
                        .is_some_and(|name| interner.resolve(name) == "forward")
                })
                .expect("specialized forward");
            assert_eq!(forward.params.len(), 2, "tensor and projected runtime carrier");
            let (target, args) = forward
                .blocks
                .iter()
                .flat_map(|b| &b.statements)
                .find_map(|s| match &s.kind {
                    MirStatementKind::Call { callee: MirCallee::Function(id), args, .. } => Some((*id, args)),
                    _ => None,
                })
                .expect("forward calls consume");
            let consume = program
                .functions
                .iter()
                .find(|f| f.id == target)
                .expect("specialized consume");
            assert_eq!(consume.params.len(), 1, "tensor carries the size, without an extra scalar");
            assert_eq!(args.len(), 1);
            assert!(consume.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(
                &s.kind, MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::TensorShapeSize(MirShapeExpr::TensorAxis { argument: 0, axis: 0 }))
            )), "consume reads the runtime tensor extent");
            radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
                .expect("runtime projection emits for CLIF");
        },
    );
}
