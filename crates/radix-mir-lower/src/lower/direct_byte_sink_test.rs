//! MIR lowering of the ruled direct encode `buf ⇇ (val ↦ list<b8, [K]> via le|be)`.
//!
//! The checker admits only a dynamic `list<b8>` receiver and an authored endian
//! conversion. Lowering evaluates the receiver, then the scalar once, and joins
//! the bytes through the extend lowering (the encode, then one loop of byte
//! appends): never a single straight-line append of the encoded buffer, which
//! would store the buffer as one element.

use super::*;
use radix_hir::{HirConversionTarget, HirId};
use radix_semantic::radix_contract::SINKING_METHOD;
use radix_types::{IndexExpr, NumericWidth};

const BUF: DefId = DefId(21);
const VAL: DefId = DefId(22);

/// A builder with a `mut list<b8>` receiver and a `u32` value bound in the entry block.
fn builder<'a>(types: &'a TypeTable, interner: &'a Interner, buf_ty: TypeId, val_ty: TypeId) -> FunctionBuilder<'a> {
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

/// (byte-list convert calls, straight-line appends in the entry block, has a loop back-edge).
fn shape(builder: &FunctionBuilder<'_>, list_ty: MirType) -> (usize, usize, bool) {
    let mut converts = 0;
    let mut entry_appends = 0;
    for (index, block) in builder.blocks.iter().enumerate() {
        for statement in &block.statements {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                continue;
            };
            match &call.intrinsic {
                MirIntrinsic::Convert(conversion) if conversion.target_ty == list_ty => converts += 1,
                MirIntrinsic::Collection(MirCollectionOp::Append) if index == 0 => entry_appends += 1,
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
    (converts, entry_appends, loops)
}

#[test]
fn direct_byte_sink_joins_the_encoded_bytes_through_the_extend_loop() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let _ = interner.intern(SINKING_METHOD);
    let b8 = types.bits(radix_types::BitsWidth::B8);
    let buf_ty = types.array(b8);
    let val_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let vacuum = types.primitive(Primitive::Void);
    let list_mir = MirType::semantic(buf_ty);

    for hint in ["le", "be"] {
        let item = encode(&mut interner, &mut types, val_ty, hint);
        let mut builder = builder(&types, &interner, buf_ty, val_ty);
        let sink = HirExpression {
            id: HirId(29),
            kind: HirExpressionKind::Path(BUF),
            ty: Some(buf_ty),
            span: Span::default(),
        };
        let expr = sink_statement(sink.clone(), item.clone(), vacuum);
        assert!(
            builder.lower_sink_into(&sink, &item, &expr).is_some(),
            "{hint}: {:?}",
            builder.errors
        );
        let (converts, entry_appends, loops) = shape(&builder, list_mir.clone());
        assert_eq!(converts, 1, "{hint}: the scalar is encoded once into the byte list");
        assert_eq!(entry_appends, 0, "{hint}: the encoded buffer is never appended as one element");
        assert!(loops, "{hint}: the bytes are joined one by one through the extend loop");
    }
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
    let mut builder = builder(&types, &interner, buf_ty, val_ty);
    let sink =
        HirExpression { id: HirId(31), kind: HirExpressionKind::Path(BUF), ty: Some(buf_ty), span: Span::default() };
    let expr = sink_statement(sink.clone(), item.clone(), vacuum);
    assert!(builder.lower_sink_into(&sink, &item, &expr).is_some(), "{:?}", builder.errors);
    let (converts, entry_appends, loops) = shape(&builder, list_mir);
    assert_eq!((converts, entry_appends, loops), (0, 1, false));
}
