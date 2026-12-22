//! `sort via asc|desc from|ref source [body]` for Rust.
//!
//! The result is always a new `Vec`: the source's elements (a set's, a map's
//! values for `from` or keys for `ref`) are cloned into rows, ordered by one
//! stable `sort_by`, and returned. Equal keys keep source order in both
//! directions: `desc` swaps the comparison's operands, it is not the reverse
//! of the ascending result. Keys compare as the MIR runner's
//! `compare_sort_values` does: integers, text (code point order) and booleans
//! by `Ord`, floats by IEEE 754 totalOrder (`total_cmp`, so `-0.0 < +0.0` and
//! NaN sorts to the ends instead of scrambling the order). Tuples compare
//! recursively in lexicographic order. Other key types keep the named refusal.

use super::ExprEmitter;
use super::reduction::{Term, term_body, write_term};
use crate::scratch::Scratch;
use crate::type_shape::type_from_id;
use crate::types::type_to_rust;
use radix_codegen_shared::CodegenError;
use radix_hir::visit::HirVisitor;
use radix_hir::{HirExpression, HirExpressionKind, HirSortDirection, HirSortSource};
use radix_types::{Type, TypeId, TypeTable};

const ORD_KEYS: [&str; 12] = [
    "i8", "i16", "i32", "i64", "isize", "u8", "u16", "u32", "u64", "usize", "bool", "String",
];

// Build comparisons component by component: Rust tuples containing floats do
// not implement Ord, and float components must retain the scalar total order.
fn key_comparison(
    ty: TypeId,
    types: &TypeTable,
    rust_type: &impl Fn(TypeId) -> String,
    left: &str,
    right: &str,
) -> Option<String> {
    if let Type::Tuple(elements) = type_from_id(ty, types) {
        let mut comparisons = elements.iter().enumerate().map(|(index, element)| {
            key_comparison(
                *element,
                types,
                rust_type,
                &format!("{left}.{index}"),
                &format!("{right}.{index}"),
            )
        });
        let mut result = comparisons.next()??;
        for comparison in comparisons {
            result.push_str(&format!(".then_with(|| {})", comparison?));
        }
        return Some(result);
    }
    let name = rust_type(ty);
    let method = if name == "f32" || name == "f64" {
        "total_cmp"
    } else if ORD_KEYS.contains(&name.as_str()) {
        "cmp"
    } else {
        return None;
    };
    Some(format!("{left}.{method}(&{right})"))
}

fn refusal() -> CodegenError {
    CodegenError::not_yet(
        "sort expression source or key type is not lowered for the rust target".to_owned(),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "rust_sort_expression_reached_codegen",
        )],
    )
}

/// A top-level return ends the selector even when an unreachable tail follows it.
fn selector_term(body: &radix_hir::HirBlock) -> Option<Term<'_>> {
    if let Some((index, value)) = body
        .statements
        .iter()
        .enumerate()
        .find_map(|(index, stmt)| {
            if let radix_hir::HirStatementKind::Return(Some(value)) = &stmt.kind {
                Some((index, value))
            } else {
                None
            }
        })
    {
        return Some(Term {
            stmts: &body.statements[..index],
            value,
        });
    }
    term_body(body)
}

// Only selector-owned returns contribute to the key; nested callbacks own theirs.
fn selector_return_type(body: &radix_hir::HirBlock) -> Option<TypeId> {
    struct Probe {
        ty: Option<TypeId>,
        nested: Vec<*const radix_hir::HirBlock>,
    }
    impl HirVisitor for Probe {
        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            radix_hir::visit::walk_stmt(self, stmt);
            if let radix_hir::HirStatementKind::Return(Some(value)) = &stmt.kind {
                if self.ty.is_none() {
                    self.ty = value.ty;
                }
            }
        }
        fn visit_block(&mut self, block: &radix_hir::HirBlock) {
            if !self.nested.contains(&(block as *const _)) {
                radix_hir::visit::walk_block(self, block);
            }
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Closure(..)) {
                return;
            }
            let body = match &expr.kind {
                HirExpressionKind::Reduction { body, .. }
                | HirExpressionKind::Sort { body, .. } => body.as_ref(),
                HirExpressionKind::Scan { body, .. } => Some(body),
                _ => None,
            };
            if let Some(body) = body {
                self.nested.push(body as *const _);
            }
            radix_hir::visit::walk_expr(self, expr);
            if body.is_some() {
                self.nested.pop();
            }
        }
    }
    let mut probe = Probe {
        ty: None,
        nested: Vec::new(),
    };
    probe.visit_block(body);
    probe.ty
}

// Prove fallthrough impossible before discarding a selector tail. Deliberately
// exclude loops and other constructs whose exits require deeper flow analysis.
fn selector_always_returns(body: &radix_hir::HirBlock) -> bool {
    body.statements.iter().any(|stmt| match &stmt.kind {
        radix_hir::HirStatementKind::Return(Some(_)) => true,
        radix_hir::HirStatementKind::Expr(expr) => match &expr.kind {
            HirExpressionKind::Block(block) => selector_always_returns(block),
            HirExpressionKind::If {
                then_block,
                else_block: Some(other),
                ..
            } => selector_always_returns(then_block) && selector_always_returns(other),
            _ => false,
        },
        _ => false,
    })
}

/// Emit a `Sort` expression as a Rust block expression yielding a `Vec`.
pub(super) fn generate_sort_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Sort {
        direction,
        source_mode,
        source,
        binding,
        body,
        ..
    } = &expr.kind
    else {
        return Err(refusal());
    };
    let (Some(result_ty), Some(source_ty)) = (expr.ty, source.ty) else {
        return Err(refusal());
    };
    let Type::Array(element) = type_from_id(result_ty, emitter.types) else {
        return Err(refusal());
    };
    let mut payload = type_from_id(source_ty, emitter.types);
    while let Type::Ref(_, inner) = payload {
        payload = type_from_id(inner, emitter.types);
    }
    let walk = match (payload, source_mode) {
        (Type::Array(_) | Type::Set(_), HirSortSource::Values) => "iter",
        (Type::Map(_, _), HirSortSource::Values) => "values",
        (Type::Map(_, _), HirSortSource::Keys) => "keys",
        _ => return Err(refusal()),
    };
    let term = match (binding, body) {
        (Some(_), Some(body)) => selector_term(body),
        (None, None) => None,
        _ => return Err(refusal()),
    };
    let key_ty = match (binding, body) {
        (Some(_), Some(body)) => selector_return_type(body).ok_or_else(refusal)?,
        (None, None) => element,
        _ => return Err(refusal()),
    };
    let key_rust = type_to_rust(emitter.codegen, key_ty, emitter.types);
    let element_rust = type_to_rust(emitter.codegen, element, emitter.types);
    let rows = emitter.codegen.scratch(Scratch::SortRows);
    let item = emitter.codegen.scratch(Scratch::SortElement);
    let (left, right) = match direction {
        HirSortDirection::Ascending => ("a", "b"),
        HirSortDirection::Descending => ("b", "a"),
        HirSortDirection::Param(_) => return Err(refusal()),
    };
    let (key_left, key_right) = if binding.is_some() {
        (format!("{left}.0"), format!("{right}.0"))
    } else {
        (left.to_owned(), right.to_owned())
    };
    let comparison = key_comparison(
        key_ty,
        emitter.types,
        &|ty| type_to_rust(emitter.codegen, ty, emitter.types),
        &key_left,
        &key_right,
    )
    .ok_or_else(refusal)?;

    emitter.writer.write("({ let mut ");
    emitter.writer.write(&rows);
    if let (Some(body), Some((def_id, _))) = (body, binding) {
        emitter
            .writer
            .write(&format!(": Vec<({key_rust}, {element_rust})> = "));
        emitter.generate_narrowed_use(source)?;
        emitter
            .writer
            .write(&format!(".{walk}().cloned().map(|{item}| {{ let "));
        emitter.writer.write(emitter.codegen.resolve_def(*def_id));
        emitter.writer.write(&format!(" = {item}.clone(); ("));
        let mut selector = body.clone();
        selector.expr = None;
        let use_term = term.as_ref().is_some_and(|term| {
            let mut prefix = selector.clone();
            prefix.statements.truncate(term.stmts.len());
            selector_return_type(&prefix).is_none()
        });
        if use_term {
            write_term(emitter, term.as_ref().ok_or_else(refusal)?)?;
        } else {
            // The tail is discarded only when all paths already returned.
            if !selector_always_returns(&selector) {
                return Err(refusal());
            }
            emitter.writer.write("(|| ");
            super::block::generate_block_with_emitter(emitter, &selector)?;
            emitter.writer.write(")()");
        }
        emitter.writer.write(&format!(", {item}) }}).collect(); "));
        emitter.writer.write(&format!(
            "{rows}.sort_by(|a, b| {comparison}); \
             {rows}.into_iter().map(|p| p.1).collect::<Vec<{element_rust}>>() }})"
        ));
    } else {
        emitter.writer.write(&format!(": Vec<{element_rust}> = "));
        emitter.generate_narrowed_use(source)?;
        emitter.writer.write(&format!(
            ".{walk}().cloned().collect(); {rows}.sort_by(|a, b| {comparison}); {rows} }})"
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "sort_test.rs"]
mod tests;
