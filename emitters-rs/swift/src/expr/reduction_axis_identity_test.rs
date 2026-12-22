use super::*;
use radix_hir::{HirBlock, HirId, HirLocal, HirLocalSize, HirModule, HirStatement};
use radix_lexer::{Interner, Span};
use radix_types::{DefId, NumericWidth, TypeTable};

// Sum identities cannot currently be written in source: exercise the HIR
// emitter contract directly, including a variable with a non-Int128 type.
#[test]
fn axis_reduction_integer_identity_uses_exact_carrier_only_for_sum() {
    let mut interner = Interner::new();
    let name = interner.intern("seed");
    let mut types = TypeTable::new();
    let int = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let span = Span::new(0, 1);
    let def = DefId(1);
    let local = HirStatement {
        id: HirId(1),
        span,
        kind: HirStatementKind::Local(HirLocal {
            def_id: def,
            name,
            ty: Some(int),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
    };
    let hir = HirModule {
        items: vec![],
        entry: Some(HirBlock::simple(vec![local], None, span)),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let value = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(def),
        ty: Some(int),
        span,
    };
    for (op, expected) in [
        (HirReductionOp::Sum, "initial: Int128(l_seed)"),
        (HirReductionOp::Max, "initial: l_seed"),
    ] {
        let reduction = TensorAxisReduction {
            source: &value,
            axis: 1,
            op,
            binding: None,
            body: None,
            identity: Some(&value),
            source_element: int,
            result_element: int,
        };
        let mut writer = CodeWriter::new();
        generate_tensor_axis_reduction(&codegen, &value, &reduction, &mut writer)
            .expect("axis reduction emits");
        let code = writer.finish();
        assert!(code.contains(expected), "{code}");
    }
}
