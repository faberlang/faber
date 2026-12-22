//! need 65f5bb07: the failable `at` read (la `apud`) on a list, tabula and
//! text is a checked read on the TypeScript target that fails with the runner's
//! report text (`at: index out of range or key missing`); a byte-buffer receiver is
//! refused by name.

use crate::expr::generate_expr;
use crate::module::TsCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirArrayElement, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: Option<radix_types::TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: Span::new(0, 1),
    }
}

fn empty_program() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

/// Emit `receiver.apud(index)` over a list, tabula, text or bytes
/// receiver and return the emitted text or the codegen error.
fn emit_at_read(kind: &str) -> Result<String, radix_codegen_shared::CodegenError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let apud = interner.intern("apud");
    let hello = interner.intern("hej");
    let (receiver, element, index) = match kind {
        "lista" => {
            let list = types.intern(Type::Array(number));
            let items = vec![HirArrayElement::Expr(expr(
                3,
                HirExpressionKind::Literal(HirLiteral::Int(10)),
                Some(number),
            ))];
            let index = expr(
                4,
                HirExpressionKind::Literal(HirLiteral::Int(1)),
                Some(number),
            );
            (
                expr(2, HirExpressionKind::Array(items), Some(list)),
                number,
                index,
            )
        }
        "tabula" => {
            let map = types.intern(Type::Map(text, number));
            let key = expr(
                4,
                HirExpressionKind::Literal(HirLiteral::String(hello)),
                Some(text),
            );
            let receiver = expr(
                2,
                HirExpressionKind::Literal(HirLiteral::String(hello)),
                Some(map),
            );
            (receiver, number, key)
        }
        "octeti" => {
            let bytes = types.primitive(Primitive::Bytes);
            let index = expr(
                4,
                HirExpressionKind::Literal(HirLiteral::Int(1)),
                Some(number),
            );
            let receiver = expr(
                2,
                HirExpressionKind::Literal(HirLiteral::String(hello)),
                Some(bytes),
            );
            (receiver, number, index)
        }
        _ => {
            let index = expr(
                4,
                HirExpressionKind::Literal(HirLiteral::Int(1)),
                Some(number),
            );
            let receiver = expr(
                2,
                HirExpressionKind::Literal(HirLiteral::String(hello)),
                Some(text),
            );
            (receiver, text, index)
        }
    };
    let call = expr(
        1,
        HirExpressionKind::MethodCall(
            Box::new(receiver),
            apud,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                span: Span::new(0, 1),
                expr: index,
            }],
            None,
        ),
        Some(element),
    );
    let program = empty_program();
    let codegen = TsCodegen::new(&program, &types, &interner);
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &call, &mut writer)?;
    Ok(writer.finish())
}

fn has_issue(error: &radix_codegen_shared::CodegenError, name: &str, value: &str) -> bool {
    error
        .args
        .iter()
        .any(|arg| arg.name == name && arg.value == value)
}

#[test]
fn at_read_on_bytes_is_refused_by_name() {
    let error = emit_at_read("octeti").expect_err("octeti `at` read is refused");
    assert!(
        has_issue(&error, "issue", "ts_at_read_unsupported_not_yet"),
        "{error:?}"
    );
}
