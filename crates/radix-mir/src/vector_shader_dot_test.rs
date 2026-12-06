//! Validation and expansion boundary for kernel integer dots.
use super::*;
use crate::MirKernelShaderStage;

#[test]
fn shader_dot4_validation_and_host_expansion() {
    let mut f = fixture(4);
    let byte = f.types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let unsigned = f.types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let i32_ty = MirType::semantic(f.types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let width4 = f.types.intern_index(IndexExpr::Literal(4));
    let width3 = f.types.intern_index(IndexExpr::Literal(3));
    f.vector = MirType::semantic(f.types.vector_with_width(byte, width4));
    let uv = MirType::semantic(f.types.vector_with_width(unsigned, width4));
    let short = MirType::semantic(f.types.vector_with_width(byte, width3));
    let short_unsigned = MirType::semantic(f.types.vector_with_width(unsigned, width3));
    let wide_byte = f.types.sized_numeric(Primitive::Int, NumericWidth::I16);
    let wide = MirType::semantic(f.types.vector_with_width(wide_byte, width4));
    let op = MirVectorOp::IntDot {
        a_signed: true,
        b_signed: false,
    };
    let mut fun = function_with(&f, op, ab(), i32_ty);
    fun.params[1].ty = uv;
    fun.shader_stage = Some(MirKernelShaderStage::Compute);
    assert!(expand(&f, &mut fun).is_empty());
    assert!(has_vector_op(&fun));
    assert!(issues(&program(fun.clone()), &f.types).is_empty());

    for (arg, ty) in [
        (0, short),
        (1, short_unsigned),
        (0, uv),
        (1, f.vector),
        (0, wide),
        (0, f.scalar),
    ] {
        let mut bad = fun.clone();
        bad.params[arg].ty = ty;
        assert!(
            !issues(&program(bad), &f.types).is_empty(),
            "malformed operand accepted"
        );
    }
    let mut bad_result = fun.clone();
    if let MirStatementKind::RuntimeCall { call, .. } = &mut bad_result.blocks[0].statements[0].kind
    {
        call.return_ty = f.scalar;
    }
    bad_result.locals[0].ty = f.scalar;
    bad_result.return_ty = f.scalar;
    assert!(
        !issues(&program(bad_result), &f.types).is_empty(),
        "malformed result accepted"
    );
    let mut bad_arity = fun.clone();
    if let MirStatementKind::RuntimeCall { call, .. } = &mut bad_arity.blocks[0].statements[0].kind
    {
        call.args.pop();
    }
    assert!(
        !issues(&program(bad_arity), &f.types).is_empty(),
        "malformed arity accepted"
    );

    let mut host = fun.clone();
    host.shader_stage = None;
    assert!(
        issues(&program(host.clone()), &f.types).contains(&DEFERRED_VECTOR_OP_SURVIVED.to_owned())
    );
    assert!(expand(&f, &mut host).is_empty());
    assert!(!has_vector_op(&host));
    assert!(issues(&program(host), &f.types).is_empty());

    let mut other = function_for(&f, &MirVectorOp::Math(MirMathFunction::Abs));
    other.shader_stage = Some(MirKernelShaderStage::Compute);
    assert!(
        issues(&program(other.clone()), &f.types).contains(&DEFERRED_VECTOR_OP_SURVIVED.to_owned())
    );
    assert!(expand(&f, &mut other).is_empty());
    assert!(!has_vector_op(&other));
}
