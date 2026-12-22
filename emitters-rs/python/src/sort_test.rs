//! `sort via asc|desc from|ref <source> [body]` lowers to `sorted(...)`: stable
//! in both directions, float keys through the totalOrder key, other key types
//! and statement bodies with a named refusal.

use super::*;
use radix_codegen_shared::CodegenError;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal,
    HirSortDirection, HirSortSource, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

fn stmt(id: u32, kind: HirStatementKind) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind,
        span: span(),
    }
}

/// One `sort` expression over a declared source `src` of type `source_ty`.
struct Probe {
    types: TypeTable,
    interner: Interner,
    source_ty: TypeId,
    result_element: TypeId,
    direction: HirSortDirection,
    mode: HirSortSource,
    key: Option<Key>,
}

/// A keyed body: the binding's type and the body block.
struct Key {
    binding_ty: TypeId,
    statements_before: bool,
    value_type: TypeId,
}

impl Probe {
    fn emit(&mut self) -> Result<String, CodegenError> {
        let src = self.interner.intern("src");
        let item = self.interner.intern("item");
        let result_ty = self.types.array(self.result_element);
        let binding_and_body = self.key.as_ref().map(|key| {
            let value = expr(
                20,
                HirExpressionKind::Binary(
                    HirBinOp::Add,
                    Box::new(expr(
                        21,
                        HirExpressionKind::Path(DefId(31)),
                        Some(key.binding_ty),
                    )),
                    Box::new(expr(
                        22,
                        HirExpressionKind::Literal(HirLiteral::Int(1)),
                        Some(key.value_type),
                    )),
                ),
                Some(key.value_type),
            );
            let statements = if key.statements_before {
                vec![stmt(
                    23,
                    HirStatementKind::Expr(expr(
                        24,
                        HirExpressionKind::Literal(HirLiteral::Int(0)),
                        Some(key.value_type),
                    )),
                )]
            } else {
                Vec::new()
            };
            (
                (DefId(31), item),
                HirBlock::simple(statements, Some(Box::new(value)), span()),
            )
        });
        let (binding, body) = match binding_and_body {
            Some((binding, body)) => (Some(binding), Some(body)),
            None => (None, None),
        };
        let sort = expr(
            10,
            HirExpressionKind::Sort {
                direction: self.direction,
                source_mode: self.mode,
                source: Box::new(expr(
                    11,
                    HirExpressionKind::Path(DefId(30)),
                    Some(self.source_ty),
                )),
                binding,
                body,
                mutable: false,
            },
            Some(result_ty),
        );
        let local = HirLocal {
            def_id: DefId(30),
            name: src,
            ty: Some(self.source_ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        };
        let hir = HirModule {
            items: Vec::new(),
            entry: Some(HirBlock::simple(
                vec![
                    stmt(1, HirStatementKind::Local(local)),
                    stmt(2, HirStatementKind::Expr(sort)),
                ],
                None,
                span(),
            )),
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        PythonCodegen::new(&hir, &self.types, &self.interner)
            .generate(&hir, &self.types, &self.interner)
            .map(|output| output.code)
    }
}

fn probe(kind: &str, element: Primitive) -> Probe {
    let mut types = TypeTable::new();
    let element = types.primitive(element);
    let source_ty = match kind {
        "list" => types.array(element),
        "set" => types.set(element),
        _ => unreachable!("collection kind"),
    };
    Probe {
        types,
        interner: Interner::new(),
        source_ty,
        result_element: element,
        direction: HirSortDirection::Ascending,
        mode: HirSortSource::Values,
        key: None,
    }
}

fn issue_is(err: &CodegenError, construct: &str) -> bool {
    err.args.iter().any(|arg| arg.value == construct)
}

#[test]
fn sort_key_type_the_runner_cannot_order_is_a_named_refusal() {
    let mut p = probe("list", Primitive::Int);
    let numerus = p.types.primitive(Primitive::Int);
    let list = p.types.intern(Type::Array(numerus));
    p.result_element = list;
    let err = p.emit().expect_err("list keys are refused");
    assert!(issue_is(&err, "sort_key_type"), "{err:?}");
}

#[test]
fn parameterized_sort_direction_is_refused() {
    let mut p = probe("list", Primitive::Int);
    p.direction = HirSortDirection::Param(p.interner.intern("policy"));
    let err = p
        .emit()
        .expect_err("unresolved sort policy must be refused");
    assert!(issue_is(&err, "sort"), "{err:?}");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "python_target_unsupported_not_yet"),
        "{err:?}"
    );
    p.direction = HirSortDirection::Descending;
    let output = p
        .emit()
        .expect("concrete descending direction remains supported");
    assert!(output.contains("reverse=True"), "{output}");
}
