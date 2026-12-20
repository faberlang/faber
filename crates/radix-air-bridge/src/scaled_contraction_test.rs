use crate::{AirToMirContext, to_mir_program};
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirOriginRole, AirParam, AirProgram,
    AirValueId,
};
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirOperand, MirPlace, MirStatementKind, MirType, MirValidationContext, validate_program,
};
use radix_semantic::scaled_contraction::{GroupFacts, NoFacts, validate_scaled_contraction};
use radix_types::scaled_contraction::{
    AxisSize, CountTerm, GroupWidth, ScaledContraction, ScaledOperand, ScaledOrientation,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId, TypeTable};

fn tensor(types: &mut TypeTable, element: TypeId, axes: &[IndexExpr]) -> TypeId {
    let axes = axes
        .iter()
        .map(|axis| types.intern_index(axis.clone()))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(axes));
    types.tensor_with_shape(element, shape)
}

// Deliberately make physical data order different from call argument order.
// Same-typed decoys make substituting another weight or scale observable.
const PEER: AirValueId = AirValueId(9);
const WEIGHTS: AirValueId = AirValueId(2);
const SCALES: AirValueId = AirValueId(3);
const BIASES: AirValueId = AirValueId(7);
const RESULT: AirValueId = AirValueId(11);

fn fixture(contract: &ScaledContraction, output: TypeId) -> AirProgram {
    let span = Span::default();
    let param = |value: AirValueId, ty| AirParam {
        value,
        source: DefId(value.0),
        name: None,
        ty,
        mode: HirParamMode::Owned,
        span,
    };
    let mut params = vec![
        param(AirValueId(0), contract.operand.weights),
        param(AirValueId(1), contract.operand.scales),
        param(SCALES, contract.operand.scales),
        param(WEIGHTS, contract.operand.weights),
    ];
    if let Some(ty) = contract.operand.biases {
        params.push(param(BIASES, ty));
    }
    params.push(param(PEER, contract.peer));
    let args = [PEER, WEIGHTS, SCALES]
        .into_iter()
        .chain(contract.operand.biases.map(|_| BIASES))
        .collect();
    AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(0),
            name: Symbol(0),
            params,
            body: AirBlock::new(
                vec![AirBinding {
                    value: RESULT,
                    expr: AirExpr::ScaledContraction {
                        contract: Box::new(contract.clone()),
                        args,
                    },
                    ty: output,
                    span,
                    role: AirOriginRole::Primal,
                }],
                Some(RESULT),
                span,
            ),
            return_ty: output,
            span,
            device: false,
            role: AirOriginRole::Primal,
        }],
    }
}

fn check_bridge(types: &TypeTable, contract: &ScaledContraction, output: TypeId) {
    let air = fixture(contract, output);
    radix_air::validate_program(&air).expect("scaled AIR binding references are visible");
    let context = AirToMirContext {
        types: Some(types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).expect("scaled contraction lowers to lazy MIR");
    validate_program(&mir, &MirValidationContext::new(types)).expect("typed scaled MIR");
    let function = &mir.functions[0];
    let params = &function.params;
    let [block] = function.blocks.as_slice() else {
        panic!("one contraction block")
    };
    let [statement] = block.statements.as_slice() else {
        panic!("no dequantization or transpose statement")
    };
    let MirStatementKind::RuntimeCall {
        call,
        destination: Some(result),
    } = &statement.kind
    else {
        panic!("one lazy contraction call expected")
    };
    let radix_mir::MirIntrinsic::ScaledContraction(carried) = &call.intrinsic else {
        panic!("must not become ordinary matmul")
    };
    assert_eq!(carried.as_ref(), contract);
    let expected = [params.last().unwrap(), &params[3], &params[2]]
        .into_iter()
        .chain(contract.operand.biases.map(|_| &params[4]));
    assert!(
        expected
            .clone()
            .map(|param| MirOperand::Place(MirPlace::local(param.local)))
            .eq(call.args.iter().cloned())
    );
    assert!(
        expected
            .map(|param| param.ty.semantic_id())
            .eq(carried.argument_types())
    );
    assert_eq!(
        function.locals.len(),
        params.len() + 1,
        "only contraction output is allocated"
    );
    assert_eq!(call.return_ty, MirType::semantic(output));
    assert_eq!(
        block.terminator.kind,
        radix_mir::MirTerminatorKind::Return(Some(MirOperand::Place(result.clone())))
    );
}

#[test]
fn scaled_contraction_preserves_bindings_for_gemm_and_gemv_in_every_orientation() {
    use IndexExpr::Literal;
    use ScaledOrientation::{Left, TransposedLeft, TransposedRight, UntransposedRight};
    let mut types = TypeTable::new();
    let i8 = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let weights = tensor(&mut types, i8, &[Literal(4), Literal(8)]);
    let scales = tensor(&mut types, f32, &[Literal(4), Literal(2)]);
    for (orientation, peer, output) in [
        (Left, vec![8, 3], vec![4, 3]),
        (Left, vec![8], vec![4]),
        (TransposedLeft, vec![4, 3], vec![8, 3]),
        (TransposedLeft, vec![4], vec![8]),
        (TransposedRight, vec![5, 8], vec![5, 4]),
        (TransposedRight, vec![8], vec![4]),
        (UntransposedRight, vec![5, 4], vec![5, 8]),
        (UntransposedRight, vec![4], vec![8]),
    ] {
        let peer = tensor(
            &mut types,
            f32,
            &peer.into_iter().map(Literal).collect::<Vec<_>>(),
        );
        let output = tensor(
            &mut types,
            f32,
            &output.into_iter().map(Literal).collect::<Vec<_>>(),
        );
        for biases in [None, Some(scales)] {
            let contract = validate_scaled_contraction(
                &types,
                ScaledOperand {
                    weights,
                    scales,
                    biases,
                },
                peer,
                orientation,
                &NoFacts,
            )
            .unwrap();
            assert_eq!(contract.evidence.rows, AxisSize::Literal(4));
            assert_eq!(contract.evidence.contracted, AxisSize::Literal(8));
            assert_eq!(contract.evidence.groups, 2);
            assert_eq!(contract.evidence.group_width, GroupWidth::Literal(4));
            check_bridge(&types, &contract, output);
        }
    }
}

#[test]
fn scaled_contraction_preserves_symbolic_width_for_untransposed_rhs() {
    use IndexExpr::{Literal, Param};
    struct ProductEquality {
        k: Symbol,
        width: Symbol,
    }
    impl GroupFacts for ProductEquality {
        fn proves_multiple_of(&self, k: &CountTerm, g: &CountTerm) -> Option<CountTerm> {
            // The fact table at this call site contains only K == 2 * W.
            (k.coefficient == 1
                && k.factors == [self.k]
                && g.coefficient == 2
                && g.factors.is_empty())
            .then(|| CountTerm {
                coefficient: 1,
                factors: vec![self.width],
            })
        }
    }
    let mut interner = Interner::new();
    let n = interner.intern("N");
    let k = interner.intern("K");
    let width = interner.intern("W");
    let mut types = TypeTable::new();
    let i8 = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let weights = tensor(&mut types, i8, &[Param(n), Param(k)]);
    let scales = tensor(&mut types, f32, &[Param(n), Literal(2)]);
    let peer = tensor(&mut types, f32, &[Param(n)]);
    let output = tensor(&mut types, f32, &[Param(k)]);
    let contract = validate_scaled_contraction(
        &types,
        ScaledOperand {
            weights,
            scales,
            biases: Some(scales),
        },
        peer,
        ScaledOrientation::UntransposedRight,
        &ProductEquality { k, width },
    )
    .unwrap();
    assert_eq!(
        contract.evidence.group_width,
        GroupWidth::Quotient(CountTerm {
            coefficient: 1,
            factors: vec![width]
        })
    );
    check_bridge(&types, &contract, output);
}

#[test]
fn scaled_contraction_bridge_refuses_rebound_types_or_missing_bias() {
    use IndexExpr::Literal;
    let mut types = TypeTable::new();
    let i8 = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let weights = tensor(&mut types, i8, &[Literal(4), Literal(8)]);
    let scales = tensor(&mut types, f32, &[Literal(4), Literal(2)]);
    let peer = tensor(&mut types, f32, &[Literal(8)]);
    let out = tensor(&mut types, f32, &[Literal(4)]);
    let contract = validate_scaled_contraction(
        &types,
        ScaledOperand {
            weights,
            scales,
            biases: Some(scales),
        },
        peer,
        ScaledOrientation::Left,
        &NoFacts,
    )
    .unwrap();
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    for bad in [
        vec![PEER, WEIGHTS, SCALES],
        vec![PEER, SCALES, WEIGHTS, BIASES],
    ] {
        let mut air = fixture(&contract, out);
        let AirExpr::ScaledContraction { args, .. } = &mut air.functions[0].body.bindings[0].expr
        else {
            unreachable!()
        };
        *args = bad;
        // Every binding is visible, but the argument list no longer describes
        // the contraction for which the semantic evidence was produced.
        radix_air::validate_program(&air).unwrap();
        let errors = to_mir_program(&air, &context).unwrap_err();
        assert_eq!(errors[0].issue, "air_to_mir_unsupported");
    }
}
