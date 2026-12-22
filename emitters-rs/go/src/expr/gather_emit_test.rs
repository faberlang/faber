//! Pins the Go `TensorTensor.Gather` route and its rank refusal.

use super::*;
use radix_hir::{DefId, HirCallArg, HirId, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

fn tensor(types: &mut TypeTable, element: TypeId, rank: usize) -> TypeId {
    let dims = (0..rank)
        .map(|extent| types.intern_index(IndexExpr::Literal(u64::try_from(extent + 1).unwrap())))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dims));
    types.tensor_with_shape(element, shape)
}

fn emit(table_rank: usize, ids_rank: usize) -> Result<(bool, String), CodegenError> {
    let mut interner = Interner::new();
    let method = interner.intern("gather");
    let mut types = TypeTable::new();
    let table_element = types.primitive(Primitive::Float);
    let ids_element = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));
    let table_ty = tensor(&mut types, table_element, table_rank);
    let ids_ty = tensor(&mut types, ids_element, ids_rank);
    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(table_ty),
        span: Span::new(0, 1),
    };
    let ids = HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Path(DefId(2)),
            ty: Some(ids_ty),
            span: Span::new(0, 1),
        },
        span: Span::new(0, 1),
    };
    let call = MethodCall {
        method,
        type_args: &[],
        args: &[ids],
        result_ty: None,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = GoCodegen::new(&hir, &types, &interner);
    let mut writer = CodeWriter::new();
    let handled = try_generate_translated_method_call(&codegen, &receiver, &call, &mut writer)?;
    Ok((handled, writer.finish()))
}

#[test]
fn rank_two_gather_calls_the_runtime_carrier() {
    let (handled, code) = emit(2, 1).expect("rank-two gather emits");
    assert!(handled);
    assert!(code.contains(".Gather("), "unexpected Go: {code}");
}

#[test]
fn gather_does_not_lower_rank_two_ids() {
    let error = emit(2, 2).expect_err("rank-two IDs must be refused");
    assert!(
        error.args.iter().any(|arg| {
            arg.name == "issue" && arg.value == "go_tensor_gather_unsupported_not_yet"
        })
    );
}

#[test]
fn gather_does_not_lower_a_rank_three_table() {
    let error = emit(3, 1).expect_err("rank-three gather must be refused");
    assert!(
        error.args.iter().any(|arg| {
            arg.name == "issue" && arg.value == "go_tensor_gather_unsupported_not_yet"
        })
    );
}
