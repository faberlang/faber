//! Emit tests for the exact integer semantics (d11-6 rulings 14, 15, 17, 19,
//! 22, 23; unit U6g).

use super::*;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirId, HirLocal, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::TypeId;

fn span() -> Span {
    Span::new(0, 1)
}

/// A codegen whose entry block declares one local per `(def, name, type)`.
fn codegen<'a>(
    types: &'a TypeTable,
    interner: &'a mut Interner,
    bindings: &[(u32, &str, TypeId)],
) -> GoCodegen<'a> {
    let locals = bindings
        .iter()
        .map(|(def, name, ty)| HirStatement {
            id: HirId(*def),
            kind: HirStatementKind::Local(HirLocal {
                def_id: DefId(*def),
                name: interner.intern(name),
                ty: Some(*ty),
                init: None,
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span: span(),
        })
        .collect();
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(locals, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    GoCodegen::new(hir, types, interner)
}

fn path(def: u32, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(def),
        kind: HirExpressionKind::Path(DefId(def)),
        ty: Some(ty),
        span: span(),
    }
}

fn binary(op: HirBinOp, lhs: HirExpression, rhs: HirExpression, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(91),
        kind: HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
        ty: Some(ty),
        span: span(),
    }
}

#[test]
fn narrowing_store_result_keeps_its_sized_carrier_before_exact_lift() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let i8_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I8);
    let cg = codegen(&types, &mut interner, &[(2, "a", i8_ty), (3, "b", i8_ty)]);
    let source = binary(HirBinOp::Add, path(2, i8_ty), path(3, i8_ty), i8_ty);
    let narrowed = HirExpression {
        id: HirId(92),
        kind: HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(i8_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: Some(exact::carrier_exit_site()),
        },
        ty: Some(i8_ty),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    exact::generate_exact_operand(&cg, &narrowed, &mut writer)
        .expect("an implicit integer store can be lifted into the exact carrier");
    let emitted = writer.finish();
    assert!(
        emitted.contains("rt.ExactI(int64(rt.ExactStore[int8]("),
        "the store returns its instantiated int8 directly before the exact lift: {emitted}"
    );
    assert!(
        !emitted.contains("int64(int8(rt.ExactStore[int8]("),
        "do not re-cast the store result through int8: {emitted}"
    );
}

#[test]
fn unsigned_narrowing_store_result_keeps_its_carrier_before_exact_lift() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U8);
    let cg = codegen(&types, &mut interner, &[(2, "a", u8_ty), (3, "b", u8_ty)]);
    let source = binary(HirBinOp::Add, path(2, u8_ty), path(3, u8_ty), u8_ty);
    let narrowed = HirExpression {
        id: HirId(92),
        kind: HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(u8_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: Some(exact::carrier_exit_site()),
        },
        ty: Some(u8_ty),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    exact::generate_exact_operand(&cg, &narrowed, &mut writer).expect("unsigned store lifts");
    let emitted = writer.finish();
    assert!(
        emitted.contains("rt.ExactU(uint64(rt.ExactStore[uint8]("),
        "the unsigned store result is lifted directly: {emitted}"
    );
}

/// The `is_exact_root` and `is_exact_node` tests are one predicate, shared by
/// the conversion and comparison sites.
#[test]
fn exact_root_and_node_predicates_agree() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let cg = codegen(&types, &mut interner, &[(2, "a", i64_ty)]);
    let sum = binary(HirBinOp::Add, path(2, i64_ty), path(2, i64_ty), i64_ty);
    let plain = path(2, i64_ty);
    assert!(exact::is_exact_root(&cg, &sum) && exact::is_exact_node(&cg, &sum));
    assert!(!exact::is_exact_root(&cg, &plain) && !exact::is_exact_node(&cg, &plain));
}
