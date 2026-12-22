//! caca80ca rule 2: an `ignotum` value (a foreign value whose type the
//! checker could not name) crossing into a `lista<T>` through an explicit
//! `↦` is the trust transfer at an import boundary. Python emits an
//! element-wise coercion loop with the target cell's builtin. Any other
//! structural target stays fail-closed.

use crate::PythonCodegen;
use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir::{
    DefId, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral,
    HirLocal, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<radix_types::TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

/// The declaration `let <target> u ← (ignotum ↦ <target>)`: an explicit
/// conversion of an `ignotum`-typed source into `lista<numerus>`,
/// `lista<textus>` or a `tabula`, built in one type table.
fn unknown_transfer_probe(target: Target) -> Result<String, CodegenError> {
    let mut interner = Interner::new();
    let slot = interner.intern("u");
    let mut types = TypeTable::new();
    let ignotum = types.primitive(Primitive::Unknown);
    let numerus = types.primitive(Primitive::Int);
    let textus = types.primitive(Primitive::String);
    let target = match target {
        Target::ListaNumerus => types.array(numerus),
        Target::ListaU8 => {
            let element = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
            types.array(element)
        }
        Target::ListaF32 => {
            let element = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
            types.array(element)
        }
        Target::ListaWrappingU8 => {
            let element = types.intern(Type::ModularWord(NumericWidth::U8));
            types.array(element)
        }
        Target::ListaSaturatingU8 => {
            let element = types.intern(Type::SaturatingWord(NumericWidth::U8));
            types.array(element)
        }
        Target::Map => types.intern(Type::Map(numerus, textus)),
    };
    let source = expr(
        1,
        HirExpressionKind::Literal(HirLiteral::Int(2)),
        Some(ignotum),
    );
    let conversio = expr(
        2,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(target),
    );
    let local = HirLocal {
        def_id: DefId(3),
        name: slot,
        ty: Some(target),
        init: Some(conversio),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(4),
                kind: HirStatementKind::Local(local),
                span: span(),
            }],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    PythonCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .map(|output| output.code)
}

#[derive(Clone, Copy)]
enum Target {
    ListaNumerus,
    ListaU8,
    ListaF32,
    ListaWrappingU8,
    ListaSaturatingU8,
    Map,
}

/// A sized numeric or policy-word element has constraints the element-wise
/// coercion loop does not enforce, so the transfer fails closed.
fn assert_unsupported(result: Result<String, CodegenError>) {
    let error = result.expect_err("a constrained element transfer must fail closed");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "python_target_unsupported_not_yet"),
        "{error}"
    );
}

#[test]
fn unknown_into_list_of_integers_emits_a_coercion_loop() {
    let code =
        unknown_transfer_probe(Target::ListaNumerus).expect("an ignotum list transfer emits");
    assert!(code.contains(" for _v in "), "{code}");
    assert!(code.contains("int(_v)"), "{code}");
}

#[test]
fn unknown_into_a_map_target_still_fails_closed() {
    assert!(unknown_transfer_probe(Target::Map).is_err());
}

#[test]
fn unknown_into_a_sized_integer_list_fails_closed() {
    assert_unsupported(unknown_transfer_probe(Target::ListaU8));
}

#[test]
fn unknown_into_a_sized_float_list_fails_closed() {
    assert_unsupported(unknown_transfer_probe(Target::ListaF32));
}

#[test]
fn unknown_into_a_wrapping_word_list_fails_closed() {
    assert_unsupported(unknown_transfer_probe(Target::ListaWrappingU8));
}

#[test]
fn unknown_into_a_saturating_word_list_fails_closed() {
    assert_unsupported(unknown_transfer_probe(Target::ListaSaturatingU8));
}
