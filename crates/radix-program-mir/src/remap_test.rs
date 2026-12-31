//! Symbol-bearing intrinsic payloads must survive merging independently
//! interned modules.

use super::remap::{remap_constant_text_symbols, remap_runtime_call_text_symbols};
use radix_mir::{
    MirConstant, MirFilumCoordinate, MirFilumReduceOp, MirIntrinsic, MirLocalId, MirProvider,
    MirProviderKind, MirRuntimeCall, MirShapeBinding, MirShapeCheck, MirShapeExpr,
    MirShapeRelation, MirStatement, MirStatementKind, MirType,
};
use radix_module::lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

#[test]
fn provider_route_symbols_keep_their_text_after_module_merge() {
    let mut source = Interner::new();
    let module = vec![source.intern("norma:process"), source.intern("process")];
    let name = source.intern("pid");
    let mut target = Interner::new();
    target.intern("unrelated-entry-symbol");
    target.intern("another-entry-symbol");
    target.intern("not-a-provider-name");
    let types = TypeTable::new();
    let mut call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Provider(MirProvider {
            kind: MirProviderKind::Package,
            module,
            name,
        }),
        args: vec![],
        return_ty: MirType::semantic(types.primitive(Primitive::Int)),
    };
    remap_runtime_call_text_symbols(&mut call, &source, &mut target);
    let MirIntrinsic::Provider(provider) = call.intrinsic else {
        panic!("provider identity changed")
    };
    assert_eq!(target.resolve(provider.module[0]), "norma:process");
    assert_eq!(target.resolve(provider.module[1]), "process");
    assert_eq!(target.resolve(provider.name), "pid");
    assert_eq!(provider.kind, MirProviderKind::Package);
}

#[test]
fn reduction_declaration_symbols_keep_their_text_after_module_merge() {
    let mut source = Interner::new();
    let filum_name = source.intern("filum_f");
    let term_binder_name = source.intern("term");
    let coordinate_name = source.intern("lane");
    let template = source.intern("lane {}");
    let mut target = Interner::new();
    target.intern("unrelated-entry-symbol");
    target.intern("another-entry-symbol");
    target.intern("third-entry-symbol");
    let types = TypeTable::new();
    let mut call = MirRuntimeCall {
        intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
            virtual_domain: None,
            ordered: true,
            op: radix_mir::MirReduceOp::Sum,
            form: radix_mir::MirFilumForm::Declared,
            term_ty: radix_mir::MirType::semantic(radix_types::TypeId(0)),
            group: None,
            filum_binder: Some(filum_name),
            term_binder: MirLocalId(0),
            term_binder_name: Some(term_binder_name),
            coordinates: vec![MirFilumCoordinate {
                local: MirLocalId(1),
                name: Some(coordinate_name),
            }],
            lane_width: 32,
            term_body: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::FormatString { template },
                        args: vec![],
                        return_ty: MirType::semantic(types.primitive(Primitive::String)),
                    },
                },
                span: Span::default(),
            }],
            term_captures: None,
            term_result: MirLocalId(2),
        }),
        args: vec![],
        return_ty: MirType::semantic(types.primitive(Primitive::Int)),
    };
    remap_runtime_call_text_symbols(&mut call, &source, &mut target);
    let MirIntrinsic::ThreadReduce(reduction) = call.intrinsic else {
        panic!("reduction identity changed")
    };
    assert!(reduction.ordered);
    let reduction_binder = reduction.filum_binder.expect("reduction binder name");
    assert_eq!(target.resolve(reduction_binder), "filum_f");
    let term_binder = reduction.term_binder_name.expect("term binder name");
    assert_eq!(target.resolve(term_binder), "term");
    let coordinate = reduction.coordinates[0].name.expect("coordinate name");
    assert_eq!(target.resolve(coordinate), "lane");
    // The captured term body is real MIR: its nested intrinsics ride the same
    // remap, or the merged program resolves a foreign symbol as template text.
    let MirStatementKind::RuntimeCall { call, .. } = &reduction.term_body[0].kind else {
        panic!("expected nested runtime call")
    };
    let MirIntrinsic::FormatString { template } = &call.intrinsic else {
        panic!("expected nested format string")
    };
    assert_eq!(target.resolve(*template), "lane {}");
}

#[test]
fn shape_check_size_binding_field_symbols_keep_their_text_after_module_merge() {
    let mut source = Interner::new();
    let field = source.intern("extent");
    let witness = MirShapeExpr::TensorFieldAxis {
        argument: 0,
        fields: vec![field],
        axis: 1,
    };
    let mut target = Interner::new();
    target.intern("unrelated-entry-symbol");
    let types = TypeTable::new();
    let mut call = MirRuntimeCall {
        intrinsic: MirIntrinsic::TensorShapeCheck(MirShapeCheck {
            relations: vec![MirShapeRelation {
                left: MirShapeExpr::Literal(1),
                right: MirShapeExpr::Literal(1),
            }],
            size_bindings: vec![MirShapeBinding {
                parameter: 0,
                witness,
            }],
        }),
        args: vec![],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
    };

    remap_runtime_call_text_symbols(&mut call, &source, &mut target);

    let MirIntrinsic::TensorShapeCheck(check) = call.intrinsic else {
        panic!("shape-check identity changed")
    };
    let MirShapeExpr::TensorFieldAxis { fields, .. } = &check.size_bindings[0].witness else {
        panic!("shape-binding witness changed")
    };
    assert_eq!(target.resolve(fields[0]), "extent");
}

#[test]
fn constant_text_symbols_keep_their_text_after_module_merge() {
    let mut source = Interner::new();
    let string = source.intern("salve");
    let pattern = source.intern("^a+$");
    let flags = source.intern("im");
    let mut target = Interner::new();
    target.intern("unrelated-entry-symbol");

    let mut constant = MirConstant::String(string);
    remap_constant_text_symbols(&mut constant, &source, &mut target);
    let MirConstant::String(string) = constant else {
        panic!("constant kind changed")
    };
    assert_eq!(target.resolve(string), "salve");

    let mut constant = MirConstant::Regex {
        pattern,
        flags: Some(flags),
    };
    remap_constant_text_symbols(&mut constant, &source, &mut target);
    let MirConstant::Regex { pattern, flags } = constant else {
        panic!("constant kind changed")
    };
    assert_eq!(target.resolve(pattern), "^a+$");
    assert_eq!(target.resolve(flags.expect("flags")), "im");
}

#[test]
fn scaled_contraction_remaps_validated_type_ids_and_proof_symbols() {
    use super::lower::rewrite_statement_type_id;
    use radix_types::TypeId;
    use radix_types::scaled_contraction::{
        AxisSize, CountTerm, GroupWidth, ScaledContraction, ScaledEvidence, ScaledOperand,
        ScaledOrientation,
    };

    let mut source = Interner::new();
    let [rows, k, left, right] = ["Rows", "K", "Left", "Right"].map(|text| source.intern(text));
    let mut target = Interner::new();
    target.intern("unrelated-entry-symbol");
    let target_right = target.intern("Right");
    let target_left = target.intern("Left");
    let [peer, weights, scales, element, output] = [0, 1, 2, 3, 4].map(TypeId);
    let contract = ScaledContraction {
        operand: ScaledOperand {
            weights,
            scales,
            biases: Some(scales),
        },
        peer,
        element,
        orientation: ScaledOrientation::UntransposedRight,
        evidence: ScaledEvidence {
            rows: AxisSize::Parameter(rows),
            contracted: AxisSize::Parameter(k),
            groups: 2,
            group_width: GroupWidth::Quotient(CountTerm {
                coefficient: 3,
                factors: vec![left, right],
            }),
        },
    };
    let mut statement = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(radix_mir::MirPlace::local(MirLocalId(4))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ScaledContraction(Box::new(contract)),
                args: [0, 1, 2, 3]
                    .map(|id| {
                        radix_mir::MirOperand::Place(radix_mir::MirPlace::local(MirLocalId(id)))
                    })
                    .to_vec(),
                return_ty: MirType::semantic(output),
            },
        },
        span: Span::default(),
    };
    let rewrites = [peer, weights, scales, element, output].map(|ty| (ty, TypeId(ty.0 + 10)));
    rewrite_statement_type_id(&mut statement, &rewrites);
    let MirStatementKind::RuntimeCall { call, .. } = &mut statement.kind else {
        unreachable!()
    };
    remap_runtime_call_text_symbols(call, &source, &mut target);
    let MirIntrinsic::ScaledContraction(contract) = &call.intrinsic else {
        unreachable!()
    };
    assert!(contract.argument_types().eq([10, 11, 12, 12].map(TypeId)));
    assert_eq!(contract.element, TypeId(13));
    assert_eq!(call.return_ty.semantic_id(), TypeId(14));
    assert_eq!(
        contract.evidence.rows,
        AxisSize::Parameter(target.intern("Rows"))
    );
    assert_eq!(
        contract.evidence.contracted,
        AxisSize::Parameter(target.intern("K"))
    );
    assert_eq!(
        contract.evidence.group_width,
        GroupWidth::Quotient(CountTerm {
            coefficient: 3,
            factors: vec![target_right, target_left]
        })
    );
    assert_eq!(
        call.args[3],
        radix_mir::MirOperand::Place(radix_mir::MirPlace::local(MirLocalId(3)))
    );
}
