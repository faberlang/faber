//! Immediately awaited free functions use native Swift async calls. Deferred
//! promise values are limited to single-use failable calls; awaits
//! requiring a synchronous call wrapper still refuse.

use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirExpression, HirExpressionKind};
use radix_types::Type;

pub(crate) fn unsupported() -> CodegenError {
    CodegenError::not_yet(
        "Swift supports immediately awaited simple calls, not stored promises or wrapped async calls",
        vec![DiagnosticArg::new("issue", "swift_promissum_unsupported")],
    )
}

pub(crate) fn directly_awaitable(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    if crate::clock::directly_awaitable(codegen, expr) {
        return true;
    }
    let HirExpressionKind::Call(callee, _, args, None) = &expr.kind else {
        return false;
    };
    let HirExpressionKind::Path(def) = callee.kind else {
        return false;
    };
    codegen.async_functions.contains(&def)
        && !codegen.is_failable_def(def)
        && expr
            .ty
            .is_some_and(|ty| matches!(codegen.ty(ty), Type::Promise(_)))
        && args.iter().all(|arg| !arg.spread)
        && codegen.return_only_size_params(def).is_empty()
        && codegen.shape_call_relations(expr.id).is_empty()
        && codegen.shape_call_size_bindings(expr.id).is_empty()
}

pub(crate) fn write_await(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(expr.kind, HirExpressionKind::Path(_))
        && matches!(
            expr.ty.map(|ty| codegen.ty(ty)),
            Some(Type::PromiseFailable(..))
        )
        && !codegen.in_call_default.get()
    {
        writer.write(if codegen.can_throw() {
            "try await "
        } else {
            "try! await "
        });
        super::generate_expr(codegen, expr, writer)?;
        writer.write("()");
        return Ok(());
    }
    if !directly_awaitable(codegen, expr) || codegen.in_call_default.get() {
        return Err(unsupported());
    }
    writer.write("await ");
    super::generate_expr(codegen, expr, writer)
}

/// The native calls here may suspend only in a body emitted directly as an
/// async Swift function. Nested Faber expressions may emit synchronous IIFEs.
pub(crate) fn direct_await_operands(
    hir: &radix_hir::HirModule,
) -> handroll::FxHashSet<radix_hir::HirId> {
    use radix_hir::{HirItemKind, HirStatementKind};

    fn operand(expr: &HirExpression) -> Option<radix_hir::HirId> {
        match &expr.kind {
            HirExpressionKind::Await(call) | HirExpressionKind::ReturnAwait(call) => Some(call.id),
            _ => None,
        }
    }
    fn collect_body_operands(
        body: &radix_hir::HirBlock,
        calls: &mut handroll::FxHashSet<radix_hir::HirId>,
    ) {
        for stmt in &body.statements {
            match &stmt.kind {
                HirStatementKind::Local(local) if local.is_await => {
                    if let Some(init) = &local.init {
                        calls.insert(init.id);
                    }
                }
                HirStatementKind::Expr(expr) => {
                    if let Some(id) = operand(expr) {
                        calls.insert(id);
                    }
                    if let HirExpressionKind::Block(block) = &expr.kind
                        && block.breakable.is_none()
                    {
                        collect_body_operands(block, calls);
                    }
                }
                HirStatementKind::Return(Some(expr)) => {
                    if let Some(id) = operand(expr) {
                        calls.insert(id);
                    }
                }
                _ => {}
            }
        }
        if let Some(id) = body.expr.as_deref().and_then(operand) {
            calls.insert(id);
        }
    }
    let mut calls = handroll::FxHashSet::default();
    if hir.entry_is_async
        && let Some(entry) = &hir.entry
    {
        collect_body_operands(entry, &mut calls);
    }
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind
            && func.is_async
            && !func.is_generator
            && let Some(body) = &func.body
        {
            collect_body_operands(body, &mut calls);
        }
    }
    calls
}

/// A stored failable call may be deferred when the enclosing block admits its
/// single-use await; argument evaluation remains in program order.
pub(crate) fn stored_call(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Call(callee, type_args, _, None) = &expr.kind else {
        return false;
    };
    let HirExpressionKind::Path(def) = callee.kind else {
        return false;
    };
    codegen.async_functions.contains(&def)
        && codegen.is_failable_def(def)
        && type_args.is_empty()
        && matches!(
            expr.ty.map(|ty| codegen.ty(ty)),
            Some(Type::PromiseFailable(..))
        )
        && codegen.return_only_size_params(def).is_empty()
        && codegen.shape_call_relations(expr.id).is_empty()
        && codegen.shape_call_size_bindings(expr.id).is_empty()
}

/// Boolean, numeric and string value arguments can be captured at carrier creation.
pub(crate) fn capture_scalar_call(codegen: &SwiftCodegen<'_>, init: &HirExpression) -> bool {
    let HirExpressionKind::Call(callee, _, args, None) = &init.kind else {
        return false;
    };
    let HirExpressionKind::Path(def) = callee.kind else {
        return false;
    };
    codegen.async_value_params.get(&def).is_some_and(|params| {
        params.len() >= args.len() && params.iter().skip(args.len()).all(|literal| *literal)
    }) && args.iter().all(|arg| {
        !arg.spread
            && arg.marker.is_none()
            && arg.name.is_none()
            && arg.expr.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(
                        radix_types::Primitive::Bool
                            | radix_types::Primitive::Int
                            | radix_types::Primitive::Float
                            | radix_types::Primitive::String
                            | radix_types::Primitive::Ascii
                    )
                )
            })
    })
}

// A fresh list of literals cannot be observed before the call; delaying its
// construction does not defer any user expression or reference an outer value.
fn pure_literal_call(codegen: &SwiftCodegen<'_>, init: &HirExpression) -> bool {
    let HirExpressionKind::Call(callee, _, args, None) = &init.kind else {
        return false;
    };
    let HirExpressionKind::Path(def) = callee.kind else {
        return false;
    };
    codegen.async_value_params.get(&def).is_some_and(|params| {
        params.len() == args.len()
    }) && args.iter().all(|arg| {
        !arg.spread && arg.marker.is_none() && arg.name.is_none() && match &arg.expr.kind {
            HirExpressionKind::Literal(radix_hir::HirLiteral::Bool(_)) => true,
            HirExpressionKind::Array(items) => arg.expr.ty.is_some_and(|ty| matches!(codegen.ty(ty), Type::Array(element) if matches!(codegen.ty(*element), Type::Primitive(radix_types::Primitive::Int)))) && items.iter().all(|item| matches!(item, radix_hir::HirArrayElement::Expr(expr) if matches!(expr.kind, HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) if i64::try_from(value).is_ok()))),
            _ => false,
        }
    })
}

/// Allow one later await when arguments are captured or pure, or bindings are
/// inert, so observable argument evaluation stays in program order.
pub(crate) fn linear_stored(
    body: &radix_hir::HirBlock,
    codegen: &SwiftCodegen<'_>,
) -> handroll::FxHashSet<radix_hir::DefId> {
    use radix_hir::HirStatementKind;
    use radix_hir::visit::{HirVisitor, walk_expr};
    struct Uses {
        def: radix_hir::DefId,
        count: usize,
    }
    impl HirVisitor for Uses {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Path(def) if def == self.def) {
                self.count += 1;
            }
            walk_expr(self, expr);
        }
    }
    // Only statement blocks are guaranteed not to repeat or become IIFEs.
    fn block_awaits(body: &radix_hir::HirBlock, def: radix_hir::DefId) -> bool {
        body.statements.iter().any(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) if local.is_await && local.await_store.is_none() => {
                matches!(local.init.as_ref().map(|init| &init.kind), Some(HirExpressionKind::Path(id)) if *id == def)
            }
            HirStatementKind::Expr(expr) => match &expr.kind {
                HirExpressionKind::Block(block) if block.breakable.is_none() => block_awaits(block, def),
                HirExpressionKind::Await(inner) => matches!(inner.kind, HirExpressionKind::Path(id) if id == def),
                _ => false,
            },
            HirStatementKind::Return(Some(expr)) => match &expr.kind {
                HirExpressionKind::ReturnAwait(inner) => matches!(inner.kind, HirExpressionKind::Path(id) if id == def),
                _ => false,
            },
            _ => false,
        })
    }
    fn block_starts_with_await(body: &radix_hir::HirBlock, def: radix_hir::DefId) -> bool {
        body.statements.first().is_some_and(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) if local.is_await && local.await_store.is_none() => {
                matches!(local.init.as_ref().map(|init| &init.kind), Some(HirExpressionKind::Path(id)) if *id == def)
            }
            HirStatementKind::Expr(expr) => match &expr.kind {
                HirExpressionKind::Block(block) if block.breakable.is_none() => block_starts_with_await(block, def),
                HirExpressionKind::Await(inner) => matches!(inner.kind, HirExpressionKind::Path(id) if id == def),
                _ => false,
            },
            HirStatementKind::Return(Some(expr)) => matches!(&expr.kind, HirExpressionKind::ReturnAwait(inner) if matches!(inner.kind, HirExpressionKind::Path(id) if id == def)),
            _ => false,
        })
    }
    let mut allowed = handroll::FxHashSet::default();
    for (index, statement) in body.statements.iter().enumerate() {
        let HirStatementKind::Local(local) = &statement.kind else {
            continue;
        };
        for (distance, later) in body.statements[index + 1..].iter().enumerate() {
            let awaited = match &later.kind {
                HirStatementKind::Local(awaited) if awaited.is_await => awaited.init.as_ref(),
                HirStatementKind::Expr(expr) => match &expr.kind {
                    HirExpressionKind::Await(inner) => Some(inner.as_ref()),
                    _ => None,
                },
                HirStatementKind::Return(Some(expr)) => match &expr.kind {
                    HirExpressionKind::ReturnAwait(inner) => Some(inner.as_ref()),
                    _ => None,
                },
                _ => None,
            };
            let nested = matches!(&later.kind, HirStatementKind::Expr(expr)
                if matches!(&expr.kind, HirExpressionKind::Block(block) if block.breakable.is_none() && block_awaits(block, local.def_id)));
            if !nested
                && !matches!(awaited.map(|expr| &expr.kind), Some(HirExpressionKind::Path(def)) if *def == local.def_id)
            {
                continue;
            }
            let nested_immediate = distance == 0
                && matches!(&later.kind, HirStatementKind::Expr(expr)
                if matches!(&expr.kind, HirExpressionKind::Block(block) if block.breakable.is_none() && block_starts_with_await(block, local.def_id)));
            if nested
                && !nested_immediate
                && !local.init.as_ref().is_some_and(|init| {
                    capture_scalar_call(codegen, init) || pure_literal_call(codegen, init)
                })
            {
                continue;
            }
            let inert_middle = body.statements[index + 1..index + distance + 1].iter().all(|stmt| {
            matches!(&stmt.kind, HirStatementKind::Local(local) if !local.is_await && local.await_store.is_none() && local.ty.is_some_and(|ty| matches!(codegen.ty(ty), Type::Primitive(radix_types::Primitive::Bool | radix_types::Primitive::Int | radix_types::Primitive::Float | radix_types::Primitive::String | radix_types::Primitive::Ascii))) && matches!(local.init.as_ref().map(|expr| &expr.kind), Some(HirExpressionKind::Literal(_))))
        });
            if distance > 0
                && !inert_middle
                && !local.init.as_ref().is_some_and(|init| {
                    capture_scalar_call(codegen, init) || pure_literal_call(codegen, init)
                })
            {
                continue;
            }
            let mut uses = Uses {
                def: local.def_id,
                count: 0,
            };
            uses.visit_block(body);
            if uses.count == 1 {
                allowed.insert(local.def_id);
            }
        }
    }
    allowed
}
