use super::*;
use crate::lower::expr::HirExpressionLoweringVisitor;
use crate::lower::{FxHashMap, Interner, TypeTable};
use radix_hir::{HirExpressionKind, HirId};

#[test]
fn selectively_imported_integer_constant_lowers_as_a_path_value() {
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Numerus);
    let def_id = DefId(91);
    let mut builder = FunctionBuilder::new(&types);
    builder
        .context
        .frozen_mut()
        .consts
        .imported_constant_bindings = FxHashMap::from_iter([(def_id, InterfaceConstValue::Int(5))]);
    let expr =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Path(def_id), ty: Some(numerus), span: Span::default() };

    let operand = builder.lower_expr_value(&expr);

    assert_eq!(operand, Some(MirOperand::Constant(MirConstant::Int(5))));
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
}

#[test]
fn imported_module_text_constant_lowers_with_its_raw_payload_symbol() {
    let types = TypeTable::new();
    let textus = types.primitive(Primitive::Textus);
    let mut interner = Interner::new();
    let text = "½ x² …";
    let symbol = interner.intern_raw(text);
    let module = DefId(92);
    let label = interner.intern("LABEL");
    let mut builder = FunctionBuilder::new(&types);
    builder.context.interner = Some(&interner);
    builder.context.frozen_mut().consts.imported_constants =
        FxHashMap::from_iter([((module, label), InterfaceConstValue::Text(text.to_owned()))]);
    let expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Field(
            Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Path(module),
                ty: None,
                span: Span::default(),
            }),
            label,
        ),
        ty: Some(textus),
        span: Span::default(),
    };

    let operand = builder.lower_expr_value(&expr);

    assert_eq!(operand, Some(MirOperand::Constant(MirConstant::String(symbol))));
    assert_eq!(interner.resolve(symbol), text, "literal payload must not be NFKC-normalized");
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
}
