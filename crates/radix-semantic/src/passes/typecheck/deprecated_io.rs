//! Split compatibility output after ordinary sink checking has typed its arguments.

use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirLiteral, HirStatement, HirStatementKind,
};
use radix_types::{Primitive, Type, TypeId, TypeTable};

use super::TypeChecker;

impl TypeChecker<'_> {
    /// FABER-2-SUNSET: the reserved receiver is provenance for compiler-generated
    /// output. Authored sink calls, even through an explicit console import, never split.
    pub(super) fn split_deprecated_output(&mut self, expr: &mut HirExpression, ty: TypeId) {
        let HirExpressionKind::SinkInto { sink, item } = &mut expr.kind else {
            return;
        };
        let HirExpressionKind::Field(receiver, member) = &sink.kind else {
            return;
        };
        let HirExpressionKind::Path(def) = receiver.kind else {
            return;
        };
        let Some(interner) = self.interner else {
            return;
        };
        if !self.resolver.get_symbol(def).is_some_and(|symbol| {
            interner.resolve(symbol.name) == crate::deprecated_io::CONSOLE_NAMESPACE
        }) {
            return;
        }
        let HirExpressionKind::FormatCall(template, args) = &mut item.kind else {
            return;
        };
        if args.len() <= 1
            || (args.len() <= 3
                && matches!(
                    args[0].kind,
                    HirExpressionKind::Literal(HirLiteral::String(_))
                ))
        {
            return;
        }
        if args
            .iter()
            .all(|arg| arg.ty.is_some_and(|ty| groups(self.types, ty)))
        {
            // Ordinary grouping rendered each argument before evaluating the next
            // one. Materialize each display value now so a later argument cannot
            // mutate a collection that was already evaluated for output.
            // Lowering interns the single slot alongside the template it built.
            let Some(slot) = interner.lookup("§") else {
                return;
            };
            *args = std::mem::take(args)
                .into_iter()
                .map(|arg| HirExpression {
                    id: self.fresh_hir_id(),
                    ty: item.ty,
                    span: arg.span,
                    kind: HirExpressionKind::FormatCall(slot, vec![arg]),
                })
                .collect();
            return;
        }
        let single = if interner.resolve(*template).ends_with('\n') {
            "§\n"
        } else {
            "§"
        };
        // The one-slot template is the template lowering interned for this form.
        let Some(template) = interner.lookup(single) else {
            return;
        };
        let is_deprecated_debug = self.presentation.deprecated_debug_ids.contains(&expr.id);
        let mut statements = Vec::with_capacity(args.len());
        // Move each original argument exactly once. Clone only the generated member access,
        // with fresh identities for every clone; no argument is visited or checked again.
        for arg in std::mem::take(args) {
            let new_sink = Box::new(HirExpression {
                id: self.fresh_hir_id(),
                kind: HirExpressionKind::Field(
                    Box::new(HirExpression {
                        id: self.fresh_hir_id(),
                        ..(**receiver).clone()
                    }),
                    *member,
                ),
                ty: sink.ty,
                span: sink.span,
            });
            let item = Box::new(HirExpression {
                id: self.fresh_hir_id(),
                kind: HirExpressionKind::FormatCall(template, vec![arg]),
                ty: item.ty,
                span: item.span,
            });
            let stmt_expr_id = self.fresh_hir_id();
            if is_deprecated_debug {
                self.presentation
                    .split_deprecated_debug_ids
                    .push(stmt_expr_id);
            }
            statements.push(HirStatement {
                id: self.fresh_hir_id(),
                kind: HirStatementKind::Expr(HirExpression {
                    id: stmt_expr_id,
                    kind: HirExpressionKind::SinkInto {
                        sink: new_sink,
                        item,
                    },
                    ty: Some(ty),
                    span: expr.span,
                }),
                span: expr.span,
            });
        }
        expr.kind = HirExpressionKind::Block(HirBlock {
            statements,
            expr: None,
            span: expr.span,
            discipline: Default::default(),
            breakable: None,
            end: None,
        });
    }
}

/// Same grouping set as the retained legacy MIR output path. In particular a
/// record or tuple doesn't force otherwise unrelated arguments onto its line.
fn groups(types: &TypeTable, mut ty: TypeId) -> bool {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Option(inner) if ty != *inner => ty = *inner,
            Type::Primitive(
                Primitive::String
                | Primitive::Bool
                | Primitive::Int
                | Primitive::Float
                | Primitive::Bytes
                | Primitive::Value
                | Primitive::Instant,
            )
            | Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Map(..)
            | Type::Set(_)
            | Type::SizedNumeric(..)
            | Type::Bits(_)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::PolicyFloat(..)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_) => return true,
            _ => return false,
        }
    }
}
