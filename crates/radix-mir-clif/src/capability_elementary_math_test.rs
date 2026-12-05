//! Named no-route gaps for unary and binary tensor math.
use super::*;

#[test]
fn elementary_math_tensor_gaps_keep_canonical_names() {
    use radix_types::{MirBinaryMathFunction, MirMathFunction};
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = MirType::semantic(types.intern(Type::Tensor(float, extent)));
    let operations = [
        (MirCollectionOp::TensorMath(MirMathFunction::Exp2), "exp2"),
        (MirCollectionOp::TensorMath(MirMathFunction::Log2), "log2"),
        (MirCollectionOp::TensorMath(MirMathFunction::Expm1), "expm1"),
        (MirCollectionOp::TensorMath(MirMathFunction::Log1p), "log1p"),
        (
            MirCollectionOp::TensorMath2(MirBinaryMathFunction::Hypot),
            "hypot",
        ),
        (
            MirCollectionOp::TensorMath2(MirBinaryMathFunction::Atan2),
            "atan2",
        ),
    ];
    for (op, name) in operations {
        let mut args = vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))];
        if matches!(op, MirCollectionOp::TensorMath2(_)) {
            args.push(MirOperand::Place(MirPlace::local(MirLocalId(1))));
        }
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, tensor), local(1, tensor)],
            temps: Vec::new(),
            statements: vec![runtime_call(MirIntrinsic::Collection(op), args, tensor)],
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let verdict = classify_with_types(&program, &types);
        assert!(
            verdict
                .gaps()
                .iter()
                .any(|gap| gap.slug() == "clif_runtime_call_not_yet"
                    && gap.shape() == format!("runtime call tensor {name}")),
            "{name}: {:?}",
            verdict.gaps()
        );
    }
}
