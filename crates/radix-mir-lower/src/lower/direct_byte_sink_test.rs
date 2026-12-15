//! MIR lowering of the ruled direct encode `buf ⇇ (val ↦ list<b8, [K]> via le|be)`.
//!
//! The checker admits only a dynamic `list<b8>` receiver and an authored endian
//! conversion. Lowering evaluates the receiver, then the scalar once, and joins
//! the bytes through one fused `AppendEncodedBytes` op in the authored byte order:
//! never an encoded list, a byte loop, or a straight-line append of the buffer.

use super::*;
use radix_hir::{HirConversionTarget, HirId};
use radix_semantic::radix_contract::SINKING_METHOD;
use radix_types::{IndexExpr, NumericWidth};

const BUF: DefId = DefId(21);
const VAL: DefId = DefId(22);

/// A builder with a `mut list<b8>` receiver and a `u32` value bound in the entry block.
fn sink_builder<'a>(
    types: &'a TypeTable,
    interner: &'a Interner,
    buf_ty: TypeId,
    val_ty: TypeId,
) -> FunctionBuilder<'a> {
    let mut builder = FunctionBuilder::new(types);
    builder.context.interner = Some(interner);
    builder.add_param(BUF, Symbol(24), buf_ty, HirParamMode::Mut, Span::default());
    builder.add_param(VAL, Symbol(25), val_ty, HirParamMode::Owned, Span::default());
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    builder
}

/// `val ↦ list<b8, [4]> via le`, typed as the bounded byte buffer.
fn encode(interner: &mut Interner, types: &mut TypeTable, val_ty: TypeId, hint: &str) -> HirExpression {
    let four = types.intern_index(IndexExpr::Literal(4));
    let encoded = types.intern(Type::BoundedBytes { capacity: four });
    let hint_sym = interner.intern(hint);
    HirExpression {
        id: HirId(26),
        ty: Some(encoded),
        kind: HirExpressionKind::Conversion {
            source: Box::new(HirExpression {
                id: HirId(27),
                kind: HirExpressionKind::Path(VAL),
                ty: Some(val_ty),
                span: Span::default(),
            }),
            target: HirConversionTarget::Type(encoded),
            params: vec![hint_sym],
            recovery: None,
            route: None,
            implicit: None,
        },
        span: Span::default(),
    }
}

fn sink_statement(sink: HirExpression, item: HirExpression, vacuum: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(28),
        kind: HirExpressionKind::SinkInto { sink: Box::new(sink), item: Box::new(item) },
        ty: Some(vacuum),
        span: Span::default(),
    }
}

/// (encoded byte appends with their byte orders, byte-list convert calls, has a loop back-edge).
///
/// Each entry-block `AppendEncodedBytes` is recorded as `(big, operands)`.
fn shape(builder: &FunctionBuilder<'_>, list_ty: MirType) -> (Vec<(bool, Vec<MirOperand>)>, usize, bool) {
    let mut fused = Vec::new();
    let mut converts = 0;
    for (index, block) in builder.blocks.iter().enumerate() {
        for statement in &block.statements {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                continue;
            };
            match &call.intrinsic {
                MirIntrinsic::Convert(conversion) if conversion.target_ty == list_ty => converts += 1,
                MirIntrinsic::Collection(MirCollectionOp::AppendEncodedBytes { big }) if index == 0 => {
                    fused.push((*big, call.args.clone()))
                }
                _ => {}
            }
        }
    }
    let loops = builder.blocks.iter().enumerate().any(|(index, block)| {
        matches!(
            block.terminator.as_ref().map(|terminator| &terminator.kind),
            Some(MirTerminatorKind::Goto(target)) if usize::try_from(target.0).ok().is_some_and(|target| target <= index)
        )
    });
    (fused, converts, loops)
}

#[test]
fn direct_byte_sink_encodes_through_one_fused_append_per_byte_order() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let _ = interner.intern(SINKING_METHOD);
    let b8 = types.bits(radix_types::BitsWidth::B8);
    let buf_ty = types.array(b8);
    let vacuum = types.primitive(Primitive::Void);
    let list_mir = MirType::semantic(buf_ty);

    for (hint, big) in [("le", false), ("be", true)] {
        for val_ty in [
            types.sized_numeric(Primitive::Int, NumericWidth::U16),
            types.sized_numeric(Primitive::Int, NumericWidth::I32),
            types.sized_numeric(Primitive::Int, NumericWidth::I64),
            types.sized_numeric(Primitive::Float, NumericWidth::F32),
            types.sized_numeric(Primitive::Float, NumericWidth::F64),
        ] {
            let item = encode(&mut interner, &mut types, val_ty, hint);
            let sink = HirExpression {
                id: HirId(29),
                kind: HirExpressionKind::Path(BUF),
                ty: Some(buf_ty),
                span: Span::default(),
            };
            let mut builder = sink_builder(&types, &interner, buf_ty, val_ty);
            let expr = sink_statement(sink.clone(), item.clone(), vacuum);
            assert!(
                builder.lower_sink_into(&sink, &item, &expr).is_some(),
                "{hint} {val_ty:?}: {:?}",
                builder.errors
            );
            let (fused, converts, loops) = shape(&builder, list_mir.clone());
            assert_eq!(converts, 0, "{hint} {val_ty:?}: no encoded list is ever built");
            assert!(!loops, "{hint} {val_ty:?}: no byte loop joins an intermediate buffer");
            let [(fused_big, operands)] =
                <Vec<(bool, Vec<MirOperand>)> as TryInto<[(_, _); 1]>>::try_into(fused).expect("one fused append")
            else {
                unreachable!()
            };
            assert_eq!(fused_big, big, "{hint} {val_ty:?}: the authored byte order is kept");

            // Receiver before value: the operands are exactly the receiver and the scalar, each
            // lowered once, in that order.
            let mut operands_of = sink_builder(&types, &interner, buf_ty, val_ty);
            let receiver = operands_of.lower_expr_value(&sink).expect("receiver");
            let value = operands_of
                .lower_expr_value(item_source(&item))
                .expect("value");
            assert_eq!(operands, vec![receiver, value], "{hint} {val_ty:?}: receiver then scalar");
            assert!(builder.errors.is_empty(), "{hint} {val_ty:?}: {:?}", builder.errors);
        }
    }
}

/// The scalar operand of an authored conversion.
fn item_source(item: &HirExpression) -> &HirExpression {
    let HirExpressionKind::Conversion { source, .. } = &item.kind else {
        panic!("not a conversion");
    };
    source
}

#[test]
fn an_ordinary_byte_item_keeps_the_single_append() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let _ = interner.intern(SINKING_METHOD);
    let b8 = types.bits(radix_types::BitsWidth::B8);
    let buf_ty = types.array(b8);
    let val_ty = b8;
    let vacuum = types.primitive(Primitive::Void);
    let list_mir = MirType::semantic(buf_ty);

    let item =
        HirExpression { id: HirId(30), kind: HirExpressionKind::Path(VAL), ty: Some(val_ty), span: Span::default() };
    let mut builder = sink_builder(&types, &interner, buf_ty, val_ty);
    let sink =
        HirExpression { id: HirId(31), kind: HirExpressionKind::Path(BUF), ty: Some(buf_ty), span: Span::default() };
    let expr = sink_statement(sink.clone(), item.clone(), vacuum);
    assert!(builder.lower_sink_into(&sink, &item, &expr).is_some(), "{:?}", builder.errors);
    let (fused, converts, loops) = shape(&builder, list_mir);
    assert!(fused.is_empty(), "an ordinary byte never takes the fused encode");
    assert_eq!((converts, loops), (0, false));
    assert!(
        builder
            .blocks
            .iter()
            .all(|block| block.statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::RuntimeCall {
                        call: MirRuntimeCall { intrinsic: MirIntrinsic::Collection(MirCollectionOp::Append), .. },
                        ..
                    }
                )
            })),
        "one ordinary append"
    );
}
