//! `sort via asc|desc from|ref <source>` expressions on the TypeScript backend.
//!
//! A sort lowers to a copy of the source as a fresh array followed by
//! `Array.prototype.sort` (stable, ES2019) with a three-way comparator that
//! matches the MIR runner's `compare_sort_values`: text by code point
//! (`order.textCompare`), booleans false before true, and every other key
//! through `order.compare` (IEEE 754 totalOrder for numbers: `-0` below `+0`,
//! NaN above every number). `desc` swaps the comparator operands, so equal keys
//! keep source order in both directions, as the runner's
//! reverse / stable sort / reverse does. A `from` map yields its values and a
//! `ref` map its keys; a set is spread. A keyed sort computes every key once,
//! in source order, then sorts the `[value, key]` pairs.

use super::exact::peel;
#[allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::{HirSortDirection, HirSortSource};

fn decline(message: &str, issue: &str) -> CodegenError {
    CodegenError {
        message: message.to_owned(),
        args: vec![DiagnosticArg::new("issue", issue)],
    }
}

/// Type of the valued `redde` in a key body.
struct KeyType(Option<TypeId>);

impl HirVisitor for KeyType {
    fn visit_block(&mut self, block: &radix_hir::HirBlock) {
        for stmt in &block.statements {
            self.visit_stmt(stmt);
        }
        // The body's tail is the key: it decides over any statement rows.
        if let Some(expr) = &block.expr {
            self.0 = expr.ty;
        }
    }

    fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
        if let radix_hir::HirStatementKind::Return(Some(value)) = &stmt.kind {
            self.0 = value.ty;
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
        // A nested closure's own `redde` is its return value, never the
        // sort key; the walk stops at the closure boundary.
        if matches!(expr.kind, radix_hir::HirExpressionKind::Closure(..)) {
            return;
        }
        radix_hir::visit::walk_expr(self, expr);
    }
}

fn is_bool_type(ty: TypeId, types: &TypeTable) -> bool {
    matches!(peel(types.get(ty), types), Type::Primitive(Primitive::Bool))
}

#[derive(Clone, Copy)]
enum Carrier {
    Array,
    Set,
    Map,
}

fn carrier(ty: TypeId, types: &TypeTable) -> Option<Carrier> {
    match peel(types.get(ty), types) {
        Type::Array(_) | Type::BoundedArray { .. } => Some(Carrier::Array),
        Type::Set(_) => Some(Carrier::Set),
        Type::Map(_, _) => Some(Carrier::Map),
        _ => None,
    }
}

/// Emit a `sort` expression as a stable sort of a fresh array copy.
pub(super) fn write_sort_expr(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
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
        return Err(decline(
            "write_sort_expr was called for a node that is not Sort",
            "ts_sort_wrong_node",
        ));
    };
    let source_carrier = source
        .ty
        .and_then(|ty| carrier(ty, codegen.types))
        .ok_or_else(|| {
            decline(
                "sort sources other than lists, sets and maps are not lowered for the ts target",
                "ts_sort_source_unsupported",
            )
        })?;
    if body
        .as_ref()
        .is_some_and(radix_codegen_shared::breakable::is_breakable)
    {
        return Err(decline(
            "sort key bodies with loop control are not lowered for the ts target",
            "ts_sort_body_loop_control_unsupported",
        ));
    }

    let (comparator, elements) = sort_comparator_and_elements(
        codegen,
        expr,
        body.as_ref(),
        *direction,
        source_carrier,
        *source_mode,
    )?;

    if let (Some((id, _)), Some(body)) = (binding, body) {
        writer.write("((__src, __key) => ");
        writer.write(elements);
        writer.write(".map((__v) => [__v, __key(__v)] as const).sort(");
        writer.write(&comparator);
        writer.write(").map((__p) => __p[0]))(");
        generate_expr(codegen, source, writer)?;
        // The binding is the result list's element type: the list
        // element, a map's value (`from`) or a map's key (`ref`).
        let element_ts = match expr.ty.map(|ty| codegen.types.get(ty)) {
            Some(Type::Array(element)) => Some(types::type_to_ts(codegen, *element)?),
            _ => None,
        };
        writer.write(", (");
        writer.write(codegen.resolve_def(*id));
        if let Some(element_ts) = element_ts {
            writer.write(": ");
            writer.write(&element_ts);
        }
        writer.write(") => ");
        super::in_body_closure(codegen, || {
            stmt::generate_function_block(codegen, body, writer)
        })?;
        writer.write(")");
    } else {
        writer.write("((__src) => ");
        writer.write(elements);
        writer.write(".sort(");
        writer.write(&comparator);
        writer.write("))(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
    }
    Ok(())
}

fn sort_comparator_and_elements(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    body: Option<&HirBlock>,
    direction: HirSortDirection,
    source_carrier: Carrier,
    source_mode: HirSortSource,
) -> Result<(String, &'static str), CodegenError> {
    // The key type decides the comparator: the body's valued `redde`, or the
    // element type of the result list when the elements are the keys.
    let key_ty = match body {
        Some(body) => {
            let mut key = KeyType(None);
            key.visit_block(body);
            key.0
        }
        None => match expr.ty.map(|ty| codegen.types.get(ty)) {
            Some(Type::Array(element)) => Some(*element),
            _ => None,
        },
    };
    let compare = match key_ty {
        Some(ty) if is_text_type(ty, codegen.types) => codegen.runtime_helper(&ORDER_TEXT_COMPARE),
        Some(ty) if is_bool_type(ty, codegen.types) => String::new(),
        _ => codegen.runtime_helper(&ORDER_COMPARE),
    };
    let (left, right) = match direction {
        HirSortDirection::Ascending => ("a", "b"),
        HirSortDirection::Descending => ("b", "a"),
        HirSortDirection::Param(_) => {
            return Err(CodegenError::not_yet(
                "parameterized sort direction is not lowered for the ts target",
                vec![DiagnosticArg::new("issue", "ts_sort_direction_unsupported")],
            ));
        }
    };
    let (key_left, key_right) = if body.is_some() {
        (format!("{left}[1]"), format!("{right}[1]"))
    } else {
        (left.to_owned(), right.to_owned())
    };
    let comparator = if compare.is_empty() {
        format!("(a, b) => {key_left} < {key_right} ? -1 : {key_left} > {key_right} ? 1 : 0")
    } else {
        format!("(a, b) => {compare}({key_left}, {key_right})")
    };
    let elements = match (source_carrier, source_mode) {
        (Carrier::Map, HirSortSource::Values) => "[...__src.values()]",
        (Carrier::Map, HirSortSource::Keys) => "[...__src.keys()]",
        (Carrier::Array | Carrier::Set, _) => "[...__src]",
    };
    Ok((comparator, elements))
}
