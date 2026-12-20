use crate::{AirToMirContext, to_mir_program};
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirOriginRole, AirParam, AirProgram,
    AirValueId,
};
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Span, Symbol};
use radix_mir::{MirIntrinsic, MirOperand, MirPlace, MirStatementKind, MirValidationContext};
use radix_semantic::routed_contraction::{RoutedContractionError, validate_routed_contraction};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId, TypeTable};

fn tensor(types: &mut TypeTable, elem: TypeId, dims: &[u64]) -> TypeId {
    let axes = dims
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(axes));
    types.tensor_with_shape(elem, shape)
}

#[test]
fn routed_contraction_dynamic_operands_and_refusals() {
    let mut types = TypeTable::new();
    let f = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let bank = tensor(&mut types, f, &[2, 2, 3]);
    let ids = tensor(&mut types, id, &[2, 3]);
    let gates = tensor(&mut types, f, &[2, 3]);
    let x = tensor(&mut types, f, &[2, 3]);
    let result = tensor(&mut types, f, &[2, 2]);
    let contract = validate_routed_contraction(&types, bank, ids, gates, x, result).unwrap();
    assert_eq!(
        contract.extents,
        [2, 2, 3, 2, 3].map(radix_types::routed_contraction::RoutedAxis::Literal)
    );
    for axis in 0..5 {
        let [mut e, mut t, mut k, mut o, mut i] = [2, 2, 3, 2, 3];
        *[&mut e, &mut t, &mut k, &mut o, &mut i][axis] = 0;
        let b = tensor(&mut types, f, &[e, o, i]);
        let d = tensor(&mut types, id, &[t, k]);
        let g = tensor(&mut types, f, &[t, k]);
        let v = tensor(&mut types, f, &[t, i]);
        let r = tensor(&mut types, f, &[t, o]);
        assert_eq!(
            validate_routed_contraction(&types, b, d, g, v, r),
            Err(RoutedContractionError::ZeroExtent)
        );
    }
    assert_eq!(
        validate_routed_contraction(&types, bank, gates, gates, x, result),
        Err(RoutedContractionError::IdsElement)
    );
    let wrong = tensor(&mut types, f, &[2, 4]);
    assert_eq!(
        validate_routed_contraction(&types, bank, ids, gates, wrong, result),
        Err(RoutedContractionError::ContractExtent)
    );
    let u = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let f64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let uids = tensor(&mut types, u, &[2, 3]);
    assert!(validate_routed_contraction(&types, bank, uids, gates, x, result).is_ok());
    let b64 = tensor(&mut types, f64, &[2, 2, 3]);
    let g64 = tensor(&mut types, f64, &[2, 3]);
    let x64 = tensor(&mut types, f64, &[2, 3]);
    let r64 = tensor(&mut types, f64, &[2, 2]);
    assert!(validate_routed_contraction(&types, b64, uids, g64, x64, r64).is_ok());
    assert_eq!(
        validate_routed_contraction(&types, bank, ids, g64, x, result),
        Err(RoutedContractionError::ElementMismatch)
    );
    let rank1 = tensor(&mut types, f, &[2]);
    assert_eq!(
        validate_routed_contraction(&types, rank1, ids, gates, x, result),
        Err(RoutedContractionError::BankRank)
    );
    assert_eq!(
        validate_routed_contraction(&types, bank, rank1, gates, x, result),
        Err(RoutedContractionError::IdsRank)
    );
    assert_eq!(
        validate_routed_contraction(&types, bank, ids, rank1, x, result),
        Err(RoutedContractionError::GatesRank)
    );
    assert_eq!(
        validate_routed_contraction(&types, bank, ids, gates, rank1, result),
        Err(RoutedContractionError::XRank)
    );
    assert_eq!(
        validate_routed_contraction(&types, bank, ids, gates, x, rank1),
        Err(RoutedContractionError::ResultRank)
    );
    let badg = tensor(&mut types, f, &[2, 4]);
    assert_eq!(
        validate_routed_contraction(&types, bank, ids, badg, x, result),
        Err(RoutedContractionError::RoutingShape)
    );
    let badx = tensor(&mut types, f, &[4, 3]);
    assert_eq!(
        validate_routed_contraction(&types, bank, ids, gates, badx, result),
        Err(RoutedContractionError::TokenExtent)
    );
    let badr = tensor(&mut types, f, &[2, 4]);
    assert_eq!(
        validate_routed_contraction(&types, bank, ids, gates, x, badr),
        Err(RoutedContractionError::ResultShape)
    );
    let ints = tensor(&mut types, id, &[2, 2, 3]);
    assert_eq!(
        validate_routed_contraction(&types, ints, ids, gates, x, result),
        Err(RoutedContractionError::FloatElement)
    );
    let span = Span::default();
    let args = vec![AirValueId(0), AirValueId(1), AirValueId(2), AirValueId(3)];
    let params = contract
        .argument_types()
        .enumerate()
        .map(|(i, ty)| AirParam {
            value: args[i],
            source: DefId(i as u32),
            name: None,
            ty,
            mode: HirParamMode::Owned,
            span,
        })
        .collect();
    let out = AirValueId(4);
    let air = AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(0),
            name: Symbol(0),
            params,
            body: AirBlock::new(
                vec![AirBinding {
                    value: out,
                    expr: AirExpr::RoutedContraction {
                        contract: Box::new(contract.clone()),
                        args,
                    },
                    ty: result,
                    span,
                    role: AirOriginRole::Primal,
                }],
                Some(out),
                span,
            ),
            return_ty: result,
            span,
            device: false,
            role: AirOriginRole::Primal,
        }],
    };
    radix_air::validate_program(&air).unwrap();
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).unwrap();
    radix_mir::validate_program(&mir, &MirValidationContext::new(&types)).unwrap();
    let function = &mir.functions[0];
    let [block] = function.blocks.as_slice() else {
        panic!("one block")
    };
    let [statement] = block.statements.as_slice() else {
        panic!("one intrinsic and no materialization")
    };
    let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
        panic!("runtime call")
    };
    assert!(matches!(&call.intrinsic, MirIntrinsic::RoutedContraction(c) if **c == contract));
    assert!(
        function
            .params
            .iter()
            .map(|p| MirOperand::Place(MirPlace::local(p.local)))
            .eq(call.args.iter().cloned())
    );
}
