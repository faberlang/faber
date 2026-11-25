//! Lowering pins for `lista ↦ tensor` error-channel propagation.

use super::*;
use crate::lower::FunctionBuilder;
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirParamMode};
use radix_lexer::{Span, Symbol};
use radix_mir::{MirCollectionOp, MirIntrinsic, MirStatementKind, MirTerminatorKind, MirType};
use radix_semantic::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

const SOURCE_DEF: DefId = DefId(1);
const SOURCE_NAME: Symbol = Symbol(1);

fn setup_types() -> (
    TypeTable,
    radix_semantic::TypeId,
    radix_semantic::TypeId,
    radix_semantic::TypeId,
) {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let numerus_ty = types.primitive(Primitive::Numerus);
    let textus_ty = types.primitive(Primitive::Textus);
    let _lista_numerus = types.intern(Type::Array(numerus_ty));
    let flat_ty = types.intern(Type::Array(f32_ty));
    let d2 = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![d2, d2]));
    let tensor_ty = types.intern(Type::Tensor(f32_ty, shape));
    (types, flat_ty, tensor_ty, textus_ty)
}

#[test]
fn literal_list_to_tensor_propagates_on_declared_error_channel_without_handler() {
    let (types, flat_ty, tensor_ty, textus_ty) = setup_types();
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(SOURCE_DEF),
        ty: Some(flat_ty),
        span: Span::default(),
    };

    // Function with declared `⇥ textus` error channel and no inner `fac`/`cape` handler or trap.
    let mut builder = FunctionBuilder::new(&types);
    builder.error_ty = Some(MirType::semantic(textus_ty));
    builder.add_param(SOURCE_DEF, SOURCE_NAME, flat_ty, HirParamMode::Owned, Span::default());
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    assert!(
        builder.tensor_from_flat_is_handled(tensor_ty),
        "declared error channel without inner handler/trap must route through failable helper"
    );

    let lowered = builder
        .lower_lista_to_tensor_conversio(&source, tensor_ty, MirType::semantic(tensor_ty), Span::default())
        .expect("list to tensor conversion lowers");
    builder.terminate_current(MirTerminatorKind::Return(Some(lowered)), Span::default());

    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    assert_eq!(builder.synthetic_functions.len(), 1, "expected one TensorFromFlat helper");
    assert_eq!(
        builder.synthetic_functions[0].error_ty,
        Some(MirType::semantic(textus_ty)),
        "helper must declare textus error channel"
    );

    let has_try_call = builder.blocks.iter().any(|block| {
        matches!(
            block.terminator.as_ref().map(|t| &t.kind),
            Some(MirTerminatorKind::TryCall { .. })
        )
    });
    let has_return_error = builder.blocks.iter().any(|block| {
        matches!(
            block.terminator.as_ref().map(|t| &t.kind),
            Some(MirTerminatorKind::ReturnError(_))
        )
    });
    assert!(has_try_call, "caller must invoke helper with TryCall");
    assert!(has_return_error, "caller must propagate count mismatch on error channel");
}

#[test]
fn literal_list_to_tensor_without_error_channel_or_handler_stays_direct() {
    let (types, flat_ty, tensor_ty, _) = setup_types();
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(SOURCE_DEF),
        ty: Some(flat_ty),
        span: Span::default(),
    };

    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(SOURCE_DEF, SOURCE_NAME, flat_ty, HirParamMode::Owned, Span::default());
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    assert!(!builder.tensor_from_flat_is_handled(tensor_ty));

    let lowered = builder
        .lower_lista_to_tensor_conversio(&source, tensor_ty, MirType::semantic(tensor_ty), Span::default())
        .expect("list to tensor conversion lowers");
    builder.terminate_current(MirTerminatorKind::Return(Some(lowered)), Span::default());

    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    assert!(builder.synthetic_functions.is_empty());
    let has_direct_tensor_from_flat = builder.blocks.iter().any(|block| {
        block.statements.iter().any(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat)
            )
        })
    });
    assert!(has_direct_tensor_from_flat);
}
